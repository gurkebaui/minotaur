"""Run 2: Huginn Sandwich Looped Transformer + MoR + TBPTT + Modul E4 (LFM3-Conv-YOCO).

Erbt den vollständigen Run-1-Stack (CoLA, LFM3 Tri-Hybrid, UltraMemV2 außerhalb des Loops,
FlashAttention-2/FlexAttention, Triton-Conv, 8-bit Muon + LOMO + FP32-CPU-EMA) und unterstützt
verlustfreies 1:1 Loop-Upcycling aus Modell-A- oder Modell-B-Checkpoints.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minotaur_models.configs import Run2Config
from minotaur_models.layers import (
    CoLALinear,
    DoubleGatedShortConv,
    MinotaurBlock,
    RMSNorm,
    _build_cu_seqlens,
    _build_flex_block_mask,
    _build_position_ids,
    _build_sdpa_mask,
    _choose_mixer,
    _flash_attn_func,
    _flash_attn_varlen_func,
    _flex_attention,
    _round_up_16,
)
from minotaur_models.losses import cut_cross_entropy_loss


def _prep_attn_meta(
    doc_ids: torch.Tensor | None,
    B: int,
    T: int,
    blocks: nn.ModuleList,
    cfg: Run2Config,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Berechnet Attention-Metadaten (cu_seqlens / FlexAttention BlockMask / SDPA-Maske) einmalig pro Sequenz."""
    cu_seqlens, max_seqlen = None, None
    global_mask, swa_mask = None, None
    flex_global, flex_swa = None, None

    use_fa_varlen = (
        cfg.hardware.use_flash_attn
        and _flash_attn_varlen_func is not None
        and doc_ids is not None
        and device.type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
    )
    use_fa_std = (
        cfg.hardware.use_flash_attn
        and _flash_attn_func is not None
        and doc_ids is None
        and device.type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
    )
    has_swa = any(blk.mixer_type == "swa" for blk in blocks)

    if use_fa_varlen:
        cu_seqlens, max_seqlen = _build_cu_seqlens(doc_ids)
    elif not use_fa_std:
        if (
            _flex_attention is not None
            and device.type == "cuda"
            and dtype in (torch.float16, torch.bfloat16)
            and T >= 128
            and (doc_ids is not None or has_swa)
        ):
            if doc_ids is not None:
                flex_global = _build_flex_block_mask(doc_ids, B, T, None, device)
            if has_swa:
                flex_swa = _build_flex_block_mask(doc_ids, B, T, cfg.swa_window, device)
        else:
            if doc_ids is not None:
                global_mask = _build_sdpa_mask(T, doc_ids, None, device)
            if has_swa:
                swa_mask = _build_sdpa_mask(T, doc_ids, cfg.swa_window, device)

    return {
        "cu_seqlens": cu_seqlens,
        "max_seqlen": max_seqlen,
        "global_mask": global_mask,
        "swa_mask": swa_mask,
        "flex_global": flex_global,
        "flex_swa": flex_swa,
    }


def _run_block_seq(
    blocks: nn.ModuleList,
    h: torch.Tensor,
    doc_ids: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    meta: dict[str, Any],
    run_ultramem: bool = True,
) -> torch.Tensor:
    for blk in blocks:
        blk_mask = meta["swa_mask"] if blk.mixer_type == "swa" else meta["global_mask"]
        blk_flex = meta["flex_swa"] if blk.mixer_type == "swa" else meta["flex_global"]
        h = blk(
            h,
            doc_ids=doc_ids,
            position_ids=position_ids,
            cu_seqlens=meta["cu_seqlens"],
            max_seqlen=meta["max_seqlen"],
            attn_mask=blk_mask,
            flex_block_mask=blk_flex,
            run_ultramem=run_ultramem,
        )
    return h


class MinotaurRun2(nn.Module):
    """Run 2: Huginn Sandwich (Prelude -> Looped Core -> Coda) + MoR + TBPTT + Modul E4."""

    def __init__(self, cfg: Run2Config):
        super().__init__()
        self.cfg: Run2Config = cfg
        total_l = cfg.prelude_layers + cfg.core_layers + cfg.coda_layers
        if total_l != cfg.n_layers:
            raise ValueError(
                f"Run2Config Layer-Summe ({total_l}) != n_layers ({cfg.n_layers}). "
                "Bitte prelude_layers + core_layers + coda_layers == n_layers setzen."
            )

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        mem_set = set(cfg.ultramem_layers) if cfg.use_ultramem else set()

        def _make_block(global_idx: int) -> MinotaurBlock:
            return MinotaurBlock(
                cfg,
                mixer_type=_choose_mixer(global_idx, cfg),
                has_ultramem=(global_idx in mem_set),
                zero_init_ultramem=False,
            )

        p_end = cfg.prelude_layers
        c_end = p_end + cfg.core_layers
        self.prelude = nn.ModuleList([_make_block(i) for i in range(0, p_end)])
        self.core = nn.ModuleList([_make_block(i) for i in range(p_end, c_end)])
        self.coda = nn.ModuleList([_make_block(i) for i in range(c_end, cfg.n_layers)])

        self.ln_f = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.init_weights_mup()

        # True Zero-Init Loop-Adapter (r=0 bleibt 1:1 Run 1; r>=1 startet exakt bei 0.0 -> verlustfreies Upcycling)
        self.loop_gate = nn.Linear(cfg.d_model, 1, bias=True)
        nn.init.zeros_(self.loop_gate.weight)
        nn.init.zeros_(self.loop_gate.bias)

        self.inject_gate = nn.Parameter(torch.zeros(1)) if cfg.use_input_injection else None

        if cfg.use_step_embeddings:
            self.step_emb = nn.Embedding(cfg.max_supported_loops, cfg.d_model)
            nn.init.zeros_(self.step_emb.weight)
        else:
            self.step_emb = None

        if cfg.use_per_loop_rmsnorm:
            self.loop_norms = nn.ModuleList(
                [RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops) for _ in range(cfg.max_supported_loops)]
            )
        else:
            self.loop_norms = None

        if cfg.use_mor:
            self.mor_router = nn.Linear(cfg.d_model, 1, bias=True)
            nn.init.zeros_(self.mor_router.weight)
            nn.init.zeros_(self.mor_router.bias)
        else:
            self.mor_router = None

        if cfg.use_yoco_conv_core:
            lin_factory = None
            if cfg.use_cola:
                rank = cfg.cola_rank_override if cfg.cola_rank_override is not None else _round_up_16(int(cfg.d_model * cfg.cola_rank_ratio))
                rr = cfg.cola_rank_override is None
                lin_factory = lambda i, o, r=rank, rnd=rr: CoLALinear(i, o, rank=r, round_rank=rnd)
            self.yoco_ln = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)
            self.yoco_conv = DoubleGatedShortConv(cfg.d_model, cfg.conv_kernel_size, linear_factory=lin_factory)
            self.yoco_gate = nn.Parameter(torch.zeros(1))
        else:
            self.yoco_ln = None
            self.yoco_conv = None
            self.yoco_gate = None

    def init_weights_mup(self) -> None:
        width_mult = (self.cfg.mup_base_width / self.cfg.d_model) if self.cfg.use_mup else 1.0
        std_hidden = 0.02 * math.sqrt(width_mult)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            elif isinstance(mod, nn.Conv1d):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Linear):
                if mod is self.lm_head:
                    continue
                if "ultramem" in name and "out_proj" in name:
                    continue
                std = std_hidden * res_scale if ("out_proj" in name or "w_out" in name) else std_hidden
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None and "head_gate" not in name:
                    nn.init.zeros_(mod.bias)

    def _apply_loop_step(
        self,
        h: torch.Tensor,
        h_prelude: torch.Tensor,
        r: int,
        doc_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        full_meta: dict[str, Any],
    ) -> torch.Tensor:
        """Führt genau eine Loop-Iteration r >= 1 (inkl. Modul E4 YOCO-Conv, Conditioning & MoR) aus."""
        B, T, D = h.shape
        if self.yoco_conv is not None and self.yoco_ln is not None and self.yoco_gate is not None:
            h = h + torch.tanh(self.yoco_gate).to(h.dtype) * self.yoco_conv(self.yoco_ln(h), doc_ids=doc_ids)

        h_in = h
        if self.inject_gate is not None:
            h_in = h_in + torch.tanh(self.inject_gate).to(h_in.dtype) * h_prelude
        if self.step_emb is not None:
            s_idx = min(r, self.cfg.max_supported_loops - 1)
            h_in = h_in + self.step_emb.weight[s_idx].to(h_in.dtype).view(1, 1, D)
        if self.loop_norms is not None:
            s_idx = min(r, self.cfg.max_supported_loops - 1)
            h_norm = self.loop_norms[s_idx](h_in)
        else:
            h_norm = h_in

        if self.mor_router is not None and self.cfg.use_mor and T > 4 and self.cfg.mor_capacity < 1.0:
            scores = torch.sigmoid(self.mor_router(h_norm).float()).squeeze(-1)  # (B, T)
            k_tok = max(1, min(T, int(round(T * self.cfg.mor_capacity))))
            _, top_idx = torch.topk(scores, k=k_tok, dim=1, sorted=False)
            top_idx, _ = torch.sort(top_idx, dim=1)  # kausale & Dokument-Reihenfolge wahren
            router_w = scores.gather(1, top_idx).to(h.dtype)

            gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, D)
            h_sub = h_norm.gather(1, gather_idx)
            doc_sub = doc_ids.gather(1, top_idx) if doc_ids is not None else None
            pos_sub = position_ids.gather(1, top_idx) if position_ids is not None else top_idx
            sub_meta = _prep_attn_meta(doc_sub, B, k_tok, self.core, self.cfg, h.device, h.dtype)

            h_sub_out = _run_block_seq(self.core, h_sub, doc_sub, pos_sub, sub_meta, run_ultramem=False)
            gate_sub = torch.tanh(self.loop_gate(h_sub))
            delta_sub = (h_sub_out - h_sub) * (gate_sub * router_w.unsqueeze(-1)).to(h.dtype)
            return h.scatter_add(1, gather_idx, delta_sub)

        h_core_out = _run_block_seq(self.core, h_norm, doc_ids, position_ids, full_meta, run_ultramem=False)
        gate = torch.tanh(self.loop_gate(h_in))
        return h + gate.to(h.dtype) * (h_core_out - h_norm)

    def forward(
        self,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
        tbptt_k: int | None = None,
    ) -> torch.Tensor:
        h = self.tok_emb(input_ids)
        B, T = input_ids.shape
        position_ids = _build_position_ids(doc_ids) if doc_ids is not None else None
        all_blocks = (*self.prelude, *self.core, *self.coda)
        full_meta = _prep_attn_meta(doc_ids, B, T, all_blocks, self.cfg, input_ids.device, h.dtype)

        h = _run_block_seq(self.prelude, h, doc_ids, position_ids, full_meta, run_ultramem=True)
        h_prelude = h

        R = max(1, int(num_loops if num_loops is not None else self.cfg.max_loops))
        k_bptt = R if (not self.training or tbptt_k is None) else max(1, min(R, int(tbptt_k)))
        no_grad_loops = R - k_bptt

        for r in range(R):
            if r < no_grad_loops:
                with torch.no_grad():
                    if r == 0:
                        h = _run_block_seq(self.core, h, doc_ids, position_ids, full_meta, run_ultramem=True)
                    else:
                        h = self._apply_loop_step(h, h_prelude.detach(), r, doc_ids, position_ids, full_meta)
                if r == no_grad_loops - 1:
                    h = h.detach()
            else:
                if r == 0:
                    h = _run_block_seq(self.core, h, doc_ids, position_ids, full_meta, run_ultramem=True)
                else:
                    h = self._apply_loop_step(h, h_prelude, r, doc_ids, position_ids, full_meta)

        h = _run_block_seq(self.coda, h, doc_ids, position_ids, full_meta, run_ultramem=True)
        h = self.ln_f(h)
        if self.cfg.use_mup:
            h = h * (float(self.cfg.mup_base_width) / float(self.cfg.d_model))
        return h

    def compute_loss(self, hidden_states: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cut_cross_entropy_loss(
            hidden_states=hidden_states,
            lm_head_weight=self.lm_head.weight,
            targets=targets,
            chunk_size=self.cfg.hardware.cce_chunk_size,
        )

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        ultramem = sum(p.numel() for n, p in self.named_parameters() if "ultramem" in n)
        adapters = sum(
            p.numel()
            for n, p in self.named_parameters()
            if any(k in n for k in ("loop_gate", "inject_gate", "step_emb", "loop_norms", "mor_router", "yoco_"))
        )
        backbone = total - ultramem - adapters
        return {"total": total, "backbone": backbone, "ultramem": ultramem, "adapters": adapters}

    @torch.no_grad()
    def upcycle_from_run1(self, ckpt_path: str) -> dict[str, int]:
        """Verlustfreies 1:1 Loop-Upcycling aus einem Run-1-Checkpoint (Modell A oder Modell B)."""
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd: dict[str, torch.Tensor] = payload.get("model_state", payload)
        dst_sd = self.state_dict()

        copied, skipped = 0, 0
        for k in ("tok_emb.weight", "ln_f.weight"):
            if k in src_sd and k in dst_sd and src_sd[k].shape == dst_sd[k].shape:
                dst_sd[k].copy_(src_sd[k].to(device=dst_sd[k].device, dtype=dst_sd[k].dtype))
                copied += 1
            else:
                skipped += 1

        p_end = self.cfg.prelude_layers
        c_end = p_end + self.cfg.core_layers
        for i in range(self.cfg.n_layers):
            src_prefix = f"layers.{i}."
            if i < p_end:
                dst_prefix = f"prelude.{i}."
            elif i < c_end:
                dst_prefix = f"core.{i - p_end}."
            else:
                dst_prefix = f"coda.{i - c_end}."

            for dst_k, dst_t in dst_sd.items():
                if not dst_k.startswith(dst_prefix):
                    continue
                src_k = src_prefix + dst_k[len(dst_prefix) :]
                if src_k in src_sd and src_sd[src_k].shape == dst_t.shape:
                    dst_t.copy_(src_sd[src_k].to(device=dst_t.device, dtype=dst_t.dtype))
                    copied += 1
                else:
                    skipped += 1

        return {"copied": copied, "skipped": skipped}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 48,
        temperature: float = 0.8,
        top_k: int = 40,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            h = self.forward(idx_cond, num_loops=num_loops)[:, -1, :]
            logits = F.linear(h, self.lm_head.weight.to(h.dtype)).float()
            if temperature <= 0.0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        if was_training:
            self.train()
        return idx
