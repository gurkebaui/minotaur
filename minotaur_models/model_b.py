"""Modell B: 3B Transformer 100% From Scratch (CoLA + LFM3 + Self-Growth + Zero-Init UltraMemV2)."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from minotaur_models.configs import ModelBConfig
from minotaur_models.layers import MinotaurBackbone
from minotaur_models.losses import cut_cross_entropy_loss


def _tile_weight_2d(src: torch.Tensor, dst_shape: tuple[int, int]) -> torch.Tensor:
    """Funktions-erhaltendes HyperCloning-Tiling für 2D-Matrizen (out, in)."""
    dst_out, dst_in = dst_shape
    src_out, src_in = src.shape
    rep_out = math.ceil(dst_out / src_out)
    rep_in = math.ceil(dst_in / src_in)
    tiled = src.repeat(rep_out, rep_in)[:dst_out, :dst_in]
    return tiled * (float(src_in) / float(dst_in))


def _tile_vec_1d(src: torch.Tensor, dst_len: int) -> torch.Tensor:
    return src.repeat(math.ceil(dst_len / src.numel()))[:dst_len]


class MinotaurModelB(MinotaurBackbone):
    """Modell B: Strikt 100% From Scratch (ohne externe Modelle/Teacher)."""

    def __init__(self, cfg: ModelBConfig, zero_init_ultramem: bool = False):
        super().__init__(cfg, zero_init_ultramem=zero_init_ultramem)
        self.cfg: ModelBConfig = cfg

    def compute_loss(self, hidden_states: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cut_cross_entropy_loss(
            hidden_states=hidden_states,
            lm_head_weight=self.lm_head.weight,
            targets=targets,
            chunk_size=self.cfg.hardware.cce_chunk_size,
        )

    @classmethod
    def build_stage1(cls, target_cfg: ModelBConfig) -> tuple["MinotaurModelB", ModelBConfig]:
        """Erzeugt den kompakten Stage-1-CoLA-Backbone (ohne UltraMemV2) für schnelles Phase-1-Training."""
        s1 = copy.deepcopy(target_cfg)
        s1.use_ultramem = False
        s1.d_model = max(64, target_cfg.d_model // target_cfg.growth_stage1_width_div)
        s1.n_heads = max(2, target_cfg.n_heads // target_cfg.growth_stage1_width_div)
        s1.n_kv_heads = max(1, min(s1.n_heads, target_cfg.n_kv_heads // target_cfg.growth_stage1_width_div))
        s1.mlp_dim = max(128, target_cfg.mlp_dim // target_cfg.growth_stage1_width_div)
        s1.n_layers = max(2, target_cfg.n_layers // target_cfg.growth_stage1_depth_div)
        s1.mla_kv_lora_rank = max(32, target_cfg.mla_kv_lora_rank // target_cfg.growth_stage1_width_div)
        return cls(s1, zero_init_ultramem=False), s1

    @torch.no_grad()
    def grow_to_target(self, target_cfg: ModelBConfig) -> "MinotaurModelB":
        """HyperCloning (Breite) + GStack (Tiefe) + Zero-Init UltraMemV2 Sparse Upcycling."""
        device = next(self.parameters()).device
        stage2 = MinotaurModelB(target_cfg, zero_init_ultramem=True).to(device)

        # 1. Breite auf Embedding / Final-Norm übertragen
        s_sd = self.state_dict()
        l_sd = stage2.state_dict()
        for k, l_t in l_sd.items():
            if k.startswith("layers.") or k == "lm_head.weight" or k not in s_sd:
                continue
            s_t = s_sd[k]
            if s_t.shape == l_t.shape:
                l_t.copy_(s_t.to(l_t.dtype))
            elif s_t.ndim == 2 and l_t.ndim == 2:
                if "tok_emb" in k:
                    rep_in = math.ceil(l_t.shape[1] / s_t.shape[1])
                    l_t.copy_(s_t.repeat(1, rep_in)[:, : l_t.shape[1]].to(l_t.dtype))
                else:
                    l_t.copy_(_tile_weight_2d(s_t.float(), l_t.shape).to(l_t.dtype))
            elif s_t.ndim == 1 and l_t.ndim == 1:
                l_t.copy_(_tile_vec_1d(s_t, l_t.numel()).to(l_t.dtype))

        # 2. Tiefe per GStack (periodisches Layer-Stacking) + Width-Cloning; UltraMemV2 bleibt Zero-Init!
        n_src = len(self.layers)
        n_dst = len(stage2.layers)
        for idx_dst in range(n_dst):
            idx_src = (idx_dst * n_src) // n_dst
            src_blk_sd = self.layers[idx_src].state_dict()
            dst_blk_sd = stage2.layers[idx_dst].state_dict()
            for k, d_t in dst_blk_sd.items():
                if k not in src_blk_sd or "ultramem" in k:
                    continue
                s_t = src_blk_sd[k]
                if s_t.shape == d_t.shape:
                    d_t.copy_(s_t.to(d_t.dtype))
                elif s_t.ndim == 2 and d_t.ndim == 2:
                    d_t.copy_(_tile_weight_2d(s_t.float(), d_t.shape).to(d_t.dtype))
                elif s_t.ndim == 1 and d_t.ndim == 1:
                    d_t.copy_(_tile_vec_1d(s_t, d_t.numel()).to(d_t.dtype))
                elif s_t.ndim == 3 and d_t.ndim == 3:
                    rep_c = math.ceil(d_t.shape[0] / s_t.shape[0])
                    d_t.copy_(s_t.repeat(rep_c, 1, 1)[: d_t.shape[0]].to(d_t.dtype))

        return stage2
