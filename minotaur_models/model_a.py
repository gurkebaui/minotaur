"""Modell A: 3B-fähiger Transformer (Externe Modelle erlaubt: Warm-Start, Pruning/Cloning & Offline Top-K Distillation)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from minotaur_models.configs import ModelAConfig
from minotaur_models.layers import MinotaurBackbone
from minotaur_models.losses import cut_cross_entropy_loss


def _adapt_tensor_2d(src: torch.Tensor, dst_shape: tuple[int, int]) -> torch.Tensor:
    """Passt 2D-Gewichte per HyperCloning (Expansion) oder Minitron-Slicing (Pruning) an."""
    dst_out, dst_in = dst_shape
    src_out, src_in = src.shape
    if dst_out == src_out and dst_in == src_in:
        return src
    if dst_out >= src_out and dst_in >= src_in:
        rep_out = math.ceil(dst_out / src_out)
        rep_in = math.ceil(dst_in / src_in)
        tiled = src.repeat(rep_out, rep_in)[:dst_out, :dst_in]
        return tiled * (float(src_in) / float(dst_in))
    # Minitron-Style Width-Pruning (Top-Slice mit Varianz-Reskalierung)
    sliced = src[: min(src_out, dst_out), : min(src_in, dst_in)]
    if sliced.shape != dst_shape:
        out = torch.zeros(dst_shape, dtype=src.dtype, device=src.device)
        out[: sliced.shape[0], : sliced.shape[1]] = sliced
        return out
    return sliced * math.sqrt(float(src_in) / float(max(1, dst_in)))


def _adapt_tensor_1d(src: torch.Tensor, dst_len: int) -> torch.Tensor:
    if src.numel() == dst_len:
        return src
    if dst_len > src.numel():
        return src.repeat(math.ceil(dst_len / src.numel()))[:dst_len]
    return src[:dst_len]


class MinotaurModelA(MinotaurBackbone):
    """Modell A: CoLA + LFM3 Tri-Hybrid + UltraMemV2 + Warm-Start + Offline Top-K Distillation."""

    def __init__(self, cfg: ModelAConfig):
        super().__init__(cfg, zero_init_ultramem=cfg.sparse_upcycle_ultramem)
        self.cfg: ModelAConfig = cfg

    def compute_loss(
        self,
        hidden_states: torch.Tensor,
        targets: torch.Tensor,
        distill_ids: torch.Tensor | None = None,
        distill_logprobs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cut_cross_entropy_loss(
            hidden_states=hidden_states,
            lm_head_weight=self.lm_head.weight,
            targets=targets,
            chunk_size=self.cfg.hardware.cce_chunk_size,
            distill_ids=distill_ids if self.cfg.use_offline_distill else None,
            distill_logprobs=distill_logprobs if self.cfg.use_offline_distill else None,
            distill_alpha=self.cfg.distill_alpha,
            distill_temp=self.cfg.distill_temp,
        )

    @torch.no_grad()
    def warm_start_from_checkpoint(self, ckpt_path: str, mode: str = "auto") -> dict[str, int]:
        """Übernimmt Gewichte aus einem kleineren/größeren Checkpoint (Cloning, Pruning oder Exakt)."""
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd: dict[str, torch.Tensor] = payload.get("model_state", payload)
        dst_sd = self.state_dict()

        # Anzahl Source-Layer erkennen für GStack / Depth-Pruning
        src_layer_indices = sorted(
            {int(k.split(".")[1]) for k in src_sd if k.startswith("layers.") and k.split(".")[1].isdigit()}
        )
        n_src = len(src_layer_indices)
        n_dst = len(self.layers)

        copied, adapted, skipped = 0, 0, 0
        # 1. Nicht-Layer-Gewichte (tok_emb, ln_f)
        for k, dst_t in dst_sd.items():
            if k.startswith("layers.") or k == "lm_head.weight":
                continue
            if k not in src_sd:
                skipped += 1
                continue
            s_t = src_sd[k]
            if s_t.shape == dst_t.shape:
                dst_t.copy_(s_t.to(dst_t.dtype))
                copied += 1
            elif s_t.ndim == 2 and dst_t.ndim == 2:
                if "tok_emb" in k:
                    rep_in = math.ceil(dst_t.shape[1] / s_t.shape[1])
                    v = min(dst_t.shape[0], s_t.shape[0])
                    dst_t[:v].copy_(s_t[:v].repeat(1, rep_in)[:, : dst_t.shape[1]].to(dst_t.dtype))
                else:
                    dst_t.copy_(_adapt_tensor_2d(s_t.float(), dst_t.shape).to(dst_t.dtype))
                adapted += 1
            elif s_t.ndim == 1 and dst_t.ndim == 1:
                dst_t.copy_(_adapt_tensor_1d(s_t, dst_t.numel()).to(dst_t.dtype))
                adapted += 1

        # 2. Layer-Gewichte (GStack / Minitron Depth Mapping, UltraMemV2 bei sparse_upcycle skippen)
        for idx_dst in range(n_dst):
            idx_src = src_layer_indices[(idx_dst * n_src) // n_dst] if n_src > 0 else 0
            src_prefix = f"layers.{idx_src}."
            dst_prefix = f"layers.{idx_dst}."
            for k, dst_t in dst_sd.items():
                if not k.startswith(dst_prefix):
                    continue
                if self.cfg.sparse_upcycle_ultramem and "ultramem" in k:
                    skipped += 1
                    continue
                s_key = src_prefix + k[len(dst_prefix) :]
                if s_key not in src_sd:
                    skipped += 1
                    continue
                s_t = src_sd[s_key]
                if s_t.shape == dst_t.shape:
                    dst_t.copy_(s_t.to(dst_t.dtype))
                    copied += 1
                elif s_t.ndim == 2 and dst_t.ndim == 2:
                    dst_t.copy_(_adapt_tensor_2d(s_t.float(), dst_t.shape).to(dst_t.dtype))
                    adapted += 1
                elif s_t.ndim == 1 and dst_t.ndim == 1:
                    dst_t.copy_(_adapt_tensor_1d(s_t, dst_t.numel()).to(dst_t.dtype))
                    adapted += 1
                elif s_t.ndim == 3 and dst_t.ndim == 3:
                    rep_c = math.ceil(dst_t.shape[0] / s_t.shape[0])
                    dst_t.copy_(s_t.repeat(rep_c, 1, 1)[: dst_t.shape[0]].to(dst_t.dtype))
                    adapted += 1

        return {"copied": copied, "adapted": adapted, "skipped": skipped}

    @torch.no_grad()
    def warm_start_from_hf(self, hf_model_name_or_path: str) -> dict[str, Any]:
        """Optionaler Warm-Start aus einem externen HuggingFace CausalLM (Embeddings & kompatible Norms)."""
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(hf_model_name_or_path, torch_dtype=torch.bfloat16)
        hf_sd = hf_model.state_dict()
        transferred = 0
        for name, p in hf_sd.items():
            if "embed_tokens" in name or "wte" in name:
                v = min(self.tok_emb.weight.shape[0], p.shape[0])
                rep_in = math.ceil(self.tok_emb.weight.shape[1] / p.shape[1])
                self.tok_emb.weight[:v].copy_(p[:v].repeat(1, rep_in)[:, : self.tok_emb.weight.shape[1]].to(self.tok_emb.weight.dtype))
                transferred += 1
                break
        del hf_model
        return {"hf_source": hf_model_name_or_path, "transferred_tensors": transferred}
