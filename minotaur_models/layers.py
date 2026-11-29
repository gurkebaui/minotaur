"""Gemeinsame Produktions-Bausteine für Modell A & Modell B:
RMSNorm, Partial RoPE, CoLALinear, ReLU2MLP, LFM3 DoubleGatedShortConv (k=7),
HybridAttention (GQA/MLA + Head-Wise Gating + SWA), UltraMemV2Layer, MinotaurBackbone.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn

from minotaur_models.configs import BaseMinotaurConfig

try:
    from liger_kernel.transformers import LigerRMSNorm as _LigerRMSNorm  # type: ignore
except Exception:
    _LigerRMSNorm = None

try:
    from flash_attn import flash_attn_func as _flash_attn_func  # type: ignore
except Exception:
    _flash_attn_func = None


def _round_up_16(x: int) -> int:
    return max(16, ((x + 15) // 16) * 16)


class RMSNorm(nn.Module):
    """RMSNorm mit automatischem Liger / F.rms_norm Dispatch."""

    def __init__(self, dim: int, eps: float = 1e-6, use_fused: bool = True):
        super().__init__()
        self.eps = eps
        self.use_fused = use_fused
        self.weight = nn.Parameter(torch.ones(dim))
        self._liger = _LigerRMSNorm(dim, eps=eps) if (use_fused and _LigerRMSNorm is not None) else None
        if self._liger is not None:
            self._liger.weight = self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._liger is not None and x.is_cuda:
            return self._liger(x)
        if self.use_fused and hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding mit Partial-RoPE-Support (LFM3)."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0, partial_frac: float = 0.5):
        super().__init__()
        rot_dim = int(head_dim * partial_frac)
        rot_dim = max(2, (rot_dim // 2) * 2)
        self.rot_dim = min(head_dim, rot_dim)
        inv_freq = 1.0 / (base ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float32) / self.rot_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def apply(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        d = self.rot_dim
        t = x.shape[-2]
        if offset + t > self.cos_cached.shape[0]:
            pos = torch.arange(offset, offset + t, device=x.device, dtype=torch.float32)
            freqs = torch.outer(pos, self.inv_freq.to(x.device))
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().to(x.dtype).unsqueeze(0).unsqueeze(1)
            sin = emb.sin().to(x.dtype).unsqueeze(0).unsqueeze(1)
        else:
            cos = self.cos_cached[offset : offset + t].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(1)
            sin = self.sin_cached[offset : offset + t].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(1)

        x_rot, x_pass = x[..., :d], x[..., d:]
        half = d // 2
        rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
        out_rot = x_rot * cos + rotated * sin
        return out_rot if x_pass.shape[-1] == 0 else torch.cat((out_rot, x_pass), dim=-1)


class CoLALinear(nn.Module):
    """CoLA Low-Rank Activation Bottleneck: up(silu(down(x)))."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = _round_up_16(rank)
        self.down = nn.Linear(in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(x)))


class ReLU2MLP(nn.Module):
    """FFN mit ReLU² oder SwiGLU und optionalem CoLA-Low-Rank-Bottleneck."""

    def __init__(self, d_model: int, mlp_dim: int, activation: str = "relu2", use_cola: bool = True, cola_rank_ratio: float = 0.25):
        super().__init__()
        self.activation = activation
        self.use_cola = use_cola
        if use_cola:
            rank = _round_up_16(int(d_model * cola_rank_ratio))
            self.w_in = CoLALinear(d_model, mlp_dim // 2, rank=rank)
            self.w_out = CoLALinear(mlp_dim // 2, d_model, rank=rank)
            self.w_gate = None
        elif activation == "swiglu":
            self.w_in = nn.Linear(d_model, mlp_dim, bias=False)
            self.w_gate = nn.Linear(d_model, mlp_dim, bias=False)
            self.w_out = nn.Linear(mlp_dim, d_model, bias=False)
        else:
            self.w_in = nn.Linear(d_model, mlp_dim, bias=False)
            self.w_gate = None
            self.w_out = nn.Linear(mlp_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_cola:
            h = self.w_in(x)
            h = F.relu(h).pow(2) if self.activation == "relu2" else F.silu(h)
            return self.w_out(h)
        if self.activation == "swiglu":
            return self.w_out(F.silu(self.w_gate(x)) * self.w_in(x))
        return self.w_out(F.relu(self.w_in(x)).pow(2))


class DoubleGatedShortConv(nn.Module):
    """LFM3 Double-Gated Short Conv (k=7) ohne Graph-Break + O(1) Ringbuffer-Decode."""

    def __init__(self, d_model: int, kernel_size: int = 7, linear_factory: Callable[[int, int], nn.Module] | None = None):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        mk_lin = linear_factory or (lambda i, o: nn.Linear(i, o, bias=False))
        self.in_proj = mk_lin(d_model, 3 * d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=True)
        self.out_proj = mk_lin(d_model, d_model)

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        _, _, D = x.shape
        b_gate, c_gate, x_v = self.in_proj(x).chunk(3, dim=-1)
        u = (torch.sigmoid(b_gate) * x_v).transpose(1, 2)
        u_pad = F.pad(u, (self.kernel_size - 1, 0))
        if doc_ids is not None:
            # Verzweigungslose EoS-Maskierung (kein CUDA-CPU-Sync unter torch.compile)
            u_win = u_pad.unfold(dimension=-1, size=self.kernel_size, step=1)
            doc_pad = F.pad(doc_ids, (self.kernel_size - 1, 0), value=-1)
            doc_win = doc_pad.unfold(dimension=-1, size=self.kernel_size, step=1)
            valid = (doc_win == doc_ids.unsqueeze(-1)).unsqueeze(1).to(u_win.dtype)
            w = self.dw_conv.weight.view(1, D, 1, self.kernel_size).to(u_win.dtype)
            y = (u_win * valid * w).sum(dim=-1) + self.dw_conv.bias.view(1, D, 1).to(u_win.dtype)
        else:
            y = self.dw_conv(u_pad)
        y = y.transpose(1, 2) * torch.sigmoid(c_gate)
        return self.out_proj(y)


class HybridAttention(nn.Module):
    """LFM3 Hybrid Attention: GQA/MLA + QK-Norm + Head-Wise Gating + SWA + EoS-Masking."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        partial_rope_frac: float = 0.5,
        use_qk_norm: bool = True,
        use_head_gating: bool = True,
        use_mla: bool = True,
        mla_kv_lora_rank: int = 192,
        window_size: int | None = None,
        use_flash_attn: bool = True,
        linear_factory: Callable[[int, int], nn.Module] | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.use_qk_norm = use_qk_norm
        self.use_head_gating = use_head_gating
        self.use_mla = use_mla
        self.window_size = window_size
        self.use_flash_attn = use_flash_attn

        mk_lin = linear_factory or (lambda i, o: nn.Linear(i, o, bias=False))
        self.q_proj = mk_lin(d_model, n_heads * self.head_dim)
        if use_mla:
            self.kv_down = nn.Linear(d_model, mla_kv_lora_rank, bias=False)
            self.kv_norm = RMSNorm(mla_kv_lora_rank, use_fused=True)
            self.k_up = nn.Linear(mla_kv_lora_rank, n_kv_heads * self.head_dim, bias=False)
            self.v_up = nn.Linear(mla_kv_lora_rank, n_kv_heads * self.head_dim, bias=False)
        else:
            self.k_proj = mk_lin(d_model, n_kv_heads * self.head_dim)
            self.v_proj = mk_lin(d_model, n_kv_heads * self.head_dim)
        self.out_proj = mk_lin(n_heads * self.head_dim, d_model)

        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, use_fused=True)
            self.k_norm = RMSNorm(self.head_dim, use_fused=True)
        if use_head_gating:
            self.head_gate = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.head_gate.bias, 2.0)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base, partial_frac=partial_rope_frac)

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_mla:
            c_kv = self.kv_norm(self.kv_down(x))
            k = self.k_up(c_kv).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_up(c_kv).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        else:
            k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = self.rope.apply(q)
        k = self.rope.apply(k)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if (
            self.use_flash_attn
            and _flash_attn_func is not None
            and doc_ids is None
            and x.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            win = (self.window_size - 1, 0) if self.window_size is not None else (-1, -1)
            attn_out = _flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True, window_size=win)
        else:
            attn_mask = None
            is_causal = True
            if self.window_size is not None or doc_ids is not None:
                pos = torch.arange(T, device=x.device)
                causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
                if self.window_size is not None:
                    causal = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < self.window_size)
                attn_mask = causal.unsqueeze(0).unsqueeze(0)
                if doc_ids is not None:
                    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
                    attn_mask = attn_mask & same_doc.unsqueeze(1)
                is_causal = False
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
            attn_out = attn_out.transpose(1, 2)

        if self.use_head_gating:
            g = torch.sigmoid(self.head_gate(x)).unsqueeze(-1)
            attn_out = attn_out * g

        return self.out_proj(attn_out.reshape(B, T, self.n_heads * self.head_dim))


class UltraMemV2Layer(nn.Module):
    """Product-Key Memory (PKM) Layer zur Parameter/FLOP-Entkopplung (~1:4 Backbone:Memory)."""

    def __init__(
        self,
        d_model: int,
        keys_sqrt: int = 512,
        num_tables: int = 2,
        top_k: int = 16,
        val_dim: int = 512,
        zero_init_out: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.keys_sqrt = keys_sqrt
        self.num_tables = num_tables
        self.top_k = top_k
        self.val_dim = val_dim
        self.total_slots = num_tables * keys_sqrt * keys_sqrt
        self.key_dim = max(32, min(128, d_model // 4))

        self.q_proj = nn.Linear(d_model, num_tables * 2 * self.key_dim, bias=False)
        self.keys1 = nn.Parameter(torch.randn(num_tables, keys_sqrt, self.key_dim) * 0.02)
        self.keys2 = nn.Parameter(torch.randn(num_tables, keys_sqrt, self.key_dim) * 0.02)
        self.values = nn.Parameter(torch.randn(self.total_slots, val_dim) * 0.02)
        self.out_proj = nn.Linear(val_dim, d_model, bias=False)
        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        N = B * T
        x_flat = x.reshape(N, self.d_model)
        q = self.q_proj(x_flat).view(N, self.num_tables, 2, self.key_dim)

        k_cand = max(4, min(self.keys_sqrt, int(math.ceil(math.sqrt(self.top_k)) * 2)))
        k_final = min(self.top_k, k_cand * k_cand)

        out_acc = torch.zeros(N, self.val_dim, device=x.device, dtype=x.dtype)
        for t_idx in range(self.num_tables):
            q1, q2 = q[:, t_idx, 0, :], q[:, t_idx, 1, :]
            s1, idx1 = torch.topk(q1 @ self.keys1[t_idx].t(), k=k_cand, dim=-1)
            s2, idx2 = torch.topk(q2 @ self.keys2[t_idx].t(), k=k_cand, dim=-1)

            grid_s = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).reshape(N, k_cand * k_cand)
            grid_i = (idx1.unsqueeze(-1) * self.keys_sqrt + idx2.unsqueeze(-2)).reshape(N, k_cand * k_cand)

            top_s, top_pos = torch.topk(grid_s, k=k_final, dim=-1)
            top_i = torch.gather(grid_i, 1, top_pos) + (t_idx * self.keys_sqrt * self.keys_sqrt)
            weights = F.softmax(top_s.float(), dim=-1).to(x.dtype)
            vals = F.embedding(top_i, self.values)
            out_acc = out_acc + (weights.unsqueeze(-1) * vals).sum(dim=1)

        out_acc = out_acc / float(self.num_tables)
        return self.out_proj(out_acc).view(B, T, self.d_model)


class MinotaurBlock(nn.Module):
    """Einheitlicher LFM3-CoLA Block (+ optionales UltraMemV2 & Selective Checkpointing)."""

    def __init__(self, cfg: BaseMinotaurConfig, mixer_type: str, has_ultramem: bool = False, zero_init_ultramem: bool = False):
        super().__init__()
        self.mixer_type = mixer_type
        self.use_selective_ckpt = cfg.hardware.use_selective_ckpt

        self.ln1 = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)
        self.ln2 = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)

        lin_factory = None
        if cfg.use_cola:
            rank = _round_up_16(int(cfg.d_model * cfg.cola_rank_ratio))
            lin_factory = lambda i, o, r=rank: CoLALinear(i, o, rank=r)

        if mixer_type == "conv":
            self.mixer = DoubleGatedShortConv(cfg.d_model, cfg.conv_kernel_size, linear_factory=lin_factory)
        else:
            win = cfg.swa_window if mixer_type == "swa" else None
            self.mixer = HybridAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                max_seq_len=cfg.max_seq_len,
                rope_base=cfg.rope_base,
                partial_rope_frac=cfg.partial_rope_frac,
                use_qk_norm=cfg.use_qk_norm,
                use_head_gating=cfg.use_head_gating,
                use_mla=cfg.use_mla,
                mla_kv_lora_rank=cfg.mla_kv_lora_rank,
                window_size=win,
                use_flash_attn=cfg.hardware.use_flash_attn,
                linear_factory=lin_factory,
            )

        self.mlp = ReLU2MLP(cfg.d_model, cfg.mlp_dim, cfg.activation, cfg.use_cola, cfg.cola_rank_ratio)
        self.ultramem = (
            UltraMemV2Layer(
                d_model=cfg.d_model,
                keys_sqrt=cfg.ultramem_keys_sqrt,
                num_tables=cfg.ultramem_num_tables,
                top_k=cfg.ultramem_top_k,
                val_dim=cfg.ultramem_val_dim,
                zero_init_out=zero_init_ultramem,
            )
            if has_ultramem
            else None
        )

    def _forward_impl(self, x: torch.Tensor, doc_ids: torch.Tensor | None) -> torch.Tensor:
        h = x + self.mixer(self.ln1(x), doc_ids=doc_ids)
        h_n = self.ln2(h)
        ffn_out = self.mlp(h_n)
        if self.ultramem is not None:
            ffn_out = ffn_out + self.ultramem(h_n)
        return h + ffn_out

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.training and self.use_selective_ckpt and torch.is_grad_enabled():
            return ckpt_fn(self._forward_impl, x, doc_ids, use_reentrant=False)
        return self._forward_impl(x, doc_ids)


def _choose_mixer(layer_idx: int, cfg: BaseMinotaurConfig) -> str:
    if not cfg.use_lfm3_hybrid:
        return "global_attn"
    mod = layer_idx % 4
    if mod in (0, 2):
        return "conv"
    if mod == 1:
        return "swa"
    return "global_attn"


class MinotaurBackbone(nn.Module):
    """Gemeinsamer Produktions-Backbone für Modell A & Modell B."""

    def __init__(self, cfg: BaseMinotaurConfig, zero_init_ultramem: bool = False):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        mem_set = set(cfg.ultramem_layers) if cfg.use_ultramem else set()
        self.layers = nn.ModuleList(
            [
                MinotaurBlock(
                    cfg,
                    mixer_type=_choose_mixer(i, cfg),
                    has_ultramem=(i in mem_set),
                    zero_init_ultramem=zero_init_ultramem,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.ln_f = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.init_weights_mup()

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

    def forward(self, input_ids: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        h = self.tok_emb(input_ids)
        for blk in self.layers:
            h = blk(h, doc_ids=doc_ids)
        return self.ln_f(h)

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        ultramem = sum(p.numel() for n, p in self.named_parameters() if "ultramem" in n)
        backbone = total - ultramem
        return {"total": total, "backbone": backbone, "ultramem": ultramem}

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 48, temperature: float = 0.8, top_k: int = 40) -> torch.Tensor:
        was_training = self.training
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            h = self.forward(idx_cond)[:, -1, :]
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
