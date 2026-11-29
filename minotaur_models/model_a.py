

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from minotaur_models.configs import ModelAConfig
from minotaur_models.layers import MinotaurBackbone
from minotaur_models.losses import cut_cross_entropy_loss


def _adapt_tensor_2d(src: torch.Tensor, dst_shape: tuple[int, int]) -> torch.Tensor:

    dst_out, dst_in = dst_shape
    src_out, src_in = src.shape
    if dst_out == src_out and dst_in == src_in:
        return src
    if dst_out >= src_out and dst_in >= src_in:
        rep_out = math.ceil(dst_out / src_out)
        rep_in = math.ceil(dst_in / src_in)
        tiled = src.repeat(rep_out, rep_in)[:dst_out, :dst_in]
        return tiled * (float(src_in) / float(dst_in))
        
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


class MinotaurModelA(MinotaurBackbone): # assembled by gemini, i know i use it a lot but it codes better than me :(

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
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd: dict[str, torch.Tensor] = payload.get("model_state", payload)
        dst_sd = self.state_dict()

        src_layer_indices = sorted(
            {int(k.split(".")[1]) for k in src_sd if k.startswith("layers.") and k.split(".")[1].isdigit()}
        )
        n_src = len(src_layer_indices)
        n_dst = len(self.layers)

        if mode == "exact" and n_src != n_dst:
            raise ValueError(f"warm_start mode='exact' erfordert gleiche Layerzahl ({n_src} != {n_dst}).")

        src_d = src_sd["tok_emb.weight"].shape[1] if "tok_emb.weight" in src_sd else self.cfg.d_model
        dst_d = self.cfg.d_model
        width_mult = float(dst_d) / float(max(1, src_d))

        if mode == "auto":
            if n_src == n_dst and src_d == dst_d:
                eff_mode = "exact"
            elif dst_d >= src_d and n_dst >= n_src:
                eff_mode = "hyperclone_gstack"
            else:
                eff_mode = "minitron_prune"
        else:
            eff_mode = mode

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
            elif eff_mode == "exact":
                raise ValueError(f"warm_start mode='exact' Shape-Mismatch bei '{k}': {s_t.shape} vs {dst_t.shape}")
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

        if (not self.cfg.use_mup) and eff_mode == "hyperclone_gstack" and width_mult > 1.0:
            self.ln_f.weight.div_(width_mult)

        # 2. Layer-Gewichte (4er-Zyklus-GStack bei HyperCloning oder Depth-Pruning; UltraMemV2 bei sparse_upcycle skippen)
        use_cycles = self.cfg.use_lfm3_hybrid and (n_src % 4 == 0) and (n_dst % 4 == 0)
        n_src_cyc = max(1, n_src // 4)
        n_dst_cyc = max(1, n_dst // 4)

        for idx_dst in range(n_dst):
            if use_cycles:
                cyc_dst, mod = divmod(idx_dst, 4)
                cyc_src = (cyc_dst * n_src_cyc) // n_dst_cyc
                is_new_copy = (eff_mode == "hyperclone_gstack") and (cyc_dst > 0) and (((cyc_dst - 1) * n_src_cyc) // n_dst_cyc == cyc_src)
                idx_src = src_layer_indices[cyc_src * 4 + mod]
            else:
                idx_src = src_layer_indices[(idx_dst * n_src) // n_dst] if n_src > 0 else 0
                is_new_copy = (eff_mode == "hyperclone_gstack") and (idx_dst > 0) and (((idx_dst - 1) * n_src) // n_dst == (idx_dst * n_src) // n_dst)

            src_prefix = f"layers.{idx_src}."
            dst_prefix = f"layers.{idx_dst}."
            dst_blk = self.layers[idx_dst]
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
                elif eff_mode == "exact":
                    raise ValueError(f"warm_start mode='exact' Shape-Mismatch bei '{k}': {s_t.shape} vs {dst_t.shape}")
                elif s_t.ndim == 2 and dst_t.ndim == 2:
                    is_conv_in_proj = (
                        dst_blk.mixer_type == "conv"
                        and k.startswith(dst_prefix + "mixer.in_proj.")
                        and (k.endswith(".up.weight") or k == dst_prefix + "mixer.in_proj.weight")
                    )
                    if is_conv_in_proj:
                        c_out = dst_t.shape[0] // 3
                        chunks = [_adapt_tensor_2d(c.float(), (c_out, dst_t.shape[1])) for c in s_t.chunk(3, dim=0)]
                        dst_t.copy_(torch.cat(chunks, dim=0).to(dst_t.dtype))
                    else:
                        dst_t.copy_(_adapt_tensor_2d(s_t.float(), dst_t.shape).to(dst_t.dtype))
                    adapted += 1
                elif s_t.ndim == 1 and dst_t.ndim == 1:
                    dst_t.copy_(_adapt_tensor_1d(s_t, dst_t.numel()).to(dst_t.dtype))
                    adapted += 1
                elif s_t.ndim == 3 and dst_t.ndim == 3:
                    rep_c = math.ceil(dst_t.shape[0] / s_t.shape[0])
                    dst_t.copy_(s_t.repeat(rep_c, 1, 1)[: dst_t.shape[0]].to(dst_t.dtype))
                    adapted += 1

            if is_new_copy:
                for proj_mod in (dst_blk.mixer.out_proj, dst_blk.mlp.w_out):
                    if hasattr(proj_mod, "up"):
                        proj_mod.up.weight.zero_()
                    elif hasattr(proj_mod, "weight"):
                        proj_mod.weight.zero_()

        return {"copied": copied, "adapted": adapted, "skipped": skipped}

    @torch.no_grad()
    def warm_start_from_hf(self, hf_model_name_or_path: str) -> dict[str, Any]:
        """Überträgt kompatible GPT-2-Embeddings eines HF-Modells; LFM3+CoLA+MLA-Layer bleiben frisch initialisiert."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t_tok = AutoTokenizer.from_pretrained(hf_model_name_or_path)
        if len(t_tok) > self.tok_emb.weight.shape[0]:
            raise ValueError(
                f"HF-Modell '{hf_model_name_or_path}' Vocab ({len(t_tok)}) > Student-Vocab ({self.tok_emb.weight.shape[0]})."
            )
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
        return {
            "hf_source": hf_model_name_or_path,
            "transferred_tensors": transferred,
            "note": "Nur Embeddings übertragen (fremde HF-Architektur != LFM3+CoLA+MLA).",
        }
