# not even looking at it rn, this is gemini. if model a code is that clean, this has to be good two.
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


def _tile_in_proj_3chunk(src: torch.Tensor, dst_shape: tuple[int, int]) -> torch.Tensor:
    """Tilet DoubleGatedShortConv.in_proj ([b_gate | c_gate | x_v]) chunkweise entlang dim=0."""
    dst_out, dst_in = dst_shape
    chunk_dst_out = dst_out // 3
    chunks = src.chunk(3, dim=0)
    tiled_chunks = [_tile_weight_2d(c, (chunk_dst_out, dst_in)) for c in chunks]
    return torch.cat(tiled_chunks, dim=0)


def _tile_vec_1d(src: torch.Tensor, dst_len: int) -> torch.Tensor:
    return src.repeat(math.ceil(dst_len / src.numel()))[:dst_len]


def _round_up_16(x: int) -> int:
    return max(16, ((x + 15) // 16) * 16)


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
        w_div = max(1, int(target_cfg.growth_stage1_width_div))
        d_div = max(1, int(target_cfg.growth_stage1_depth_div))
        s1.d_model = max(64, target_cfg.d_model // w_div)
        s1.n_heads = max(2, target_cfg.n_heads // w_div)
        s1.n_kv_heads = max(1, min(s1.n_heads, target_cfg.n_kv_heads // w_div))
        s1.mlp_dim = max(128, target_cfg.mlp_dim // w_div)
        if target_cfg.use_lfm3_hybrid:
            s1.n_layers = max(4, ((target_cfg.n_layers // d_div) // 4) * 4)
        else:
            s1.n_layers = max(2, target_cfg.n_layers // d_div)
        s1.mla_kv_lora_rank = max(32, target_cfg.mla_kv_lora_rank // w_div)
        if target_cfg.use_cola:
            target_rank = target_cfg.cola_rank_override or _round_up_16(int(target_cfg.d_model * target_cfg.cola_rank_ratio))
            s1.cola_rank_override = max(8, target_rank // w_div)
        return cls(s1, zero_init_ultramem=False), s1

    @torch.no_grad()
    def grow_to_target(self, target_cfg: ModelBConfig) -> "MinotaurModelB":
        """Funktions-erhaltendes HyperCloning (Breite) + 4er-Zyklus-GStack (Tiefe) + Zero-Init UltraMemV2."""
        p0 = next(self.parameters())
        device, dtype = p0.device, p0.dtype
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with torch.device(device):
                stage2 = MinotaurModelB(target_cfg, zero_init_ultramem=True)
        finally:
            torch.set_default_dtype(prev_dtype)

        # 1. Breite auf Embedding / Final-Norm übertragen
        width_mult = float(target_cfg.d_model) / float(max(1, self.cfg.d_model))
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

        # Ohne muP-Logit-Scaling skaliert Tied-LM-Head mit width_mult -> ln_f ausgleichen
        if (not target_cfg.use_mup) and width_mult > 1.0:
            stage2.ln_f.weight.div_(width_mult)

        # 2. Tiefe per 4er-Zyklus-GStack (erhält conv/swa/global_attn exakt) + Zero-Init für Duplikate
        n_src = len(self.layers)
        n_dst = len(stage2.layers)
        use_cycles = target_cfg.use_lfm3_hybrid and (n_src % 4 == 0) and (n_dst % 4 == 0)
        n_src_cyc = max(1, n_src // 4)
        n_dst_cyc = max(1, n_dst // 4)

        for idx_dst in range(n_dst):
            if use_cycles:
                cyc_dst, mod = divmod(idx_dst, 4)
                cyc_src = (cyc_dst * n_src_cyc) // n_dst_cyc
                is_new_copy = (cyc_dst > 0) and (((cyc_dst - 1) * n_src_cyc) // n_dst_cyc == cyc_src)
                idx_src = cyc_src * 4 + mod
            else:
                idx_src = (idx_dst * n_src) // n_dst
                is_new_copy = (idx_dst > 0) and (((idx_dst - 1) * n_src) // n_dst == idx_src)

            src_blk = self.layers[idx_src]
            dst_blk = stage2.layers[idx_dst]
            src_blk_sd = src_blk.state_dict()
            dst_blk_sd = dst_blk.state_dict()
            for k, d_t in dst_blk_sd.items():
                if k not in src_blk_sd or "ultramem" in k:
                    continue
                s_t = src_blk_sd[k]
                if s_t.shape == d_t.shape:
                    d_t.copy_(s_t.to(d_t.dtype))
                elif s_t.ndim == 2 and d_t.ndim == 2:
                    is_conv_in_proj = (
                        dst_blk.mixer_type == "conv"
                        and k.startswith("mixer.in_proj.")
                        and (k.endswith(".up.weight") or k == "mixer.in_proj.weight")
                    )
                    if is_conv_in_proj:
                        d_t.copy_(_tile_in_proj_3chunk(s_t.float(), d_t.shape).to(d_t.dtype))
                    else:
                        d_t.copy_(_tile_weight_2d(s_t.float(), d_t.shape).to(d_t.dtype))
                elif s_t.ndim == 1 and d_t.ndim == 1:
                    d_t.copy_(_tile_vec_1d(s_t, d_t.numel()).to(d_t.dtype))
                elif s_t.ndim == 3 and d_t.ndim == 3:
                    rep_c = math.ceil(d_t.shape[0] / s_t.shape[0])
                    d_t.copy_(s_t.repeat(rep_c, 1, 1)[: d_t.shape[0]].to(d_t.dtype))

            if is_new_copy:
                # Kopierte Residual-Blöcke auf 0 setzen -> exakte Identität beim Übergang
                for proj_mod in (dst_blk.mixer.out_proj, dst_blk.mlp.w_out):
                    if hasattr(proj_mod, "up"):
                        proj_mod.up.weight.zero_()
                    elif hasattr(proj_mod, "weight"):
                        proj_mod.weight.zero_()

        return stage2
