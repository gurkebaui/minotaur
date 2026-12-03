

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn

from minotaur_models.configs import BaseMinotaurConfig
from minotaur_models.kernels import masked_depthwise_conv1d

try:
    from liger_kernel.transformers import LigerRMSNorm as _LigerRMSNorm  # type: ignore
except Exception:
    _LigerRMSNorm = None

try:
    from flash_attn import flash_attn_func as _flash_attn_func  # type: ignore
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func  # type: ignore
except Exception:
    _flash_attn_func = None
    _flash_attn_varlen_func = None

try:
    from torch.nn.attention.flex_attention import create_block_mask as _create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention
except Exception:
    _create_block_mask = None
    _flex_attention = None

_COMPILED_FLEX_ATTN = None


def _get_flex_attention():
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None and _flex_attention is not None:
        _COMPILED_FLEX_ATTN = torch.compile(_flex_attention)
    return _COMPILED_FLEX_ATTN


@torch.compiler.disable
def _build_flex_block_mask(
    doc_ids: torch.Tensor | None,
    B: int,
    T: int,
    window_size: int | None,
    device: torch.device,
):
    if _create_block_mask is None:
        return None
    if doc_ids is not None:
        def mask_mod(b, h, q_idx, kv_idx):
            c = q_idx >= kv_idx
            sd = doc_ids[b, q_idx] == doc_ids[b, kv_idx]
            if window_size is not None:
                return c & sd & ((q_idx - kv_idx) < window_size)
            return c & sd

        return _create_block_mask(mask_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=device)

    def mask_mod(b, h, q_idx, kv_idx):
        c = q_idx >= kv_idx
        if window_size is not None:
            return c & ((q_idx - kv_idx) < window_size)
        return c

    return _create_block_mask(mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=device)


def _build_position_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Setzt RoPE-Positionen pro gepacktem Dokument auf 0 zurück (ohne CPU-Sync)."""
    B, T = doc_ids.shape
    pos = torch.arange(T, device=doc_ids.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    is_start = torch.zeros((B, T), device=doc_ids.device, dtype=torch.bool)
    is_start[:, 0] = True
    if T > 1:
        is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    start_pos = torch.where(is_start, pos, torch.zeros_like(pos))
    doc_start, _ = torch.cummax(start_pos, dim=1)
    return pos - doc_start


def _build_cu_seqlens(doc_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Erzeugt cu_seqlens (int32) und max_seqlen für FlashAttention varlen aus gepackten doc_ids."""
    B, T = doc_ids.shape
    is_start = torch.zeros((B, T), device=doc_ids.device, dtype=torch.bool)
    is_start[:, 0] = True
    if T > 1:
        is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    starts = torch.nonzero(is_start.reshape(-1), as_tuple=False).squeeze(-1).to(torch.int32)
    total = torch.tensor([B * T], device=doc_ids.device, dtype=torch.int32)
    cu_seqlens = torch.cat([starts, total], dim=0)
    return cu_seqlens, int(T)


def _build_sdpa_mask(T: int, doc_ids: torch.Tensor | None, window_size: int | None, device: torch.device) -> torch.Tensor:
    """Erzeugt eine kausale (optional SWA + doc_ids) Bool-Maske für SDPA-Fallback."""
    pos = torch.arange(T, device=device)
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
    if window_size is not None:
        causal = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < window_size)
    mask = causal.unsqueeze(0).unsqueeze(0)
    if doc_ids is not None:
        same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
        mask = mask & same_doc.unsqueeze(1)
    return mask


def _round_up_16(x: int) -> int:
    return max(16, ((x + 15) // 16) * 16) # we round cause i not rich enough for fp32 :(


class RMSNorm(nn.Module): # it is rms norm, what else to say (but it is fast cause gemini did magic (kernels))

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
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps).to(x.dtype)
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module): # advanced RoPE cause lfm showed how to do it (thanks mr lfm)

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

    def apply(self, x: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        d = self.rot_dim
        t = x.shape[-2]
        if position_ids is not None:
            max_p = int(position_ids.shape[-1])
            if max_p > self.cos_cached.shape[0]:
                pos = torch.arange(max_p, device=x.device, dtype=torch.float32)
                freqs = torch.outer(pos, self.inv_freq.to(x.device))
                emb = torch.cat((freqs, freqs), dim=-1)
                cos_tbl = emb.cos().to(x.dtype)
                sin_tbl = emb.sin().to(x.dtype)
            else:
                cos_tbl = self.cos_cached.to(device=x.device, dtype=x.dtype)
                sin_tbl = self.sin_cached.to(device=x.device, dtype=x.dtype)
            cos = cos_tbl[position_ids].unsqueeze(1)
            sin = sin_tbl[position_ids].unsqueeze(1)
        elif offset + t > self.cos_cached.shape[0]:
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


class CoLALinear(nn.Module):  # Linear Low-Rank Faktorisierung (optional mit SiLU)

    def __init__(self, in_features: int, out_features: int, rank: int, round_rank: bool = True, use_silu: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_silu = use_silu
        self.rank = _round_up_16(rank) if round_rank else max(8, int(rank))
        self.down = nn.Linear(in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x)
        return self.up(F.silu(h) if self.use_silu else h)


class ReLU2MLP(nn.Module):  # Sauberes SwiGLU (Dense oder Linear-CoLA) + optionales ReLU²

    def __init__(
        self,
        d_model: int,
        mlp_dim: int,
        activation: str = "swiglu",
        use_cola: bool = False,
        cola_rank_ratio: float = 0.35,
        cola_rank_override: int | None = None,
        cola_use_silu: bool = False,
    ):
        super().__init__()
        self.activation = activation
        self.use_cola = use_cola
        if use_cola:
            rank = cola_rank_override if cola_rank_override is not None else _round_up_16(int(d_model * cola_rank_ratio))
            rr = cola_rank_override is None
            if activation == "swiglu":
                self.w_gate_in = CoLALinear(d_model, 2 * mlp_dim, rank=rank, round_rank=rr, use_silu=cola_use_silu)
                self.w_in = None
                self.w_gate = None
                self.w_out = CoLALinear(mlp_dim, d_model, rank=rank, round_rank=rr, use_silu=cola_use_silu)
            else:
                self.w_gate_in = None
                self.w_in = CoLALinear(d_model, mlp_dim // 2, rank=rank, round_rank=rr, use_silu=cola_use_silu)
                self.w_out = CoLALinear(mlp_dim // 2, d_model, rank=rank, round_rank=rr, use_silu=cola_use_silu)
                self.w_gate = None
        elif activation == "swiglu":
            self.w_gate_in = nn.Linear(d_model, 2 * mlp_dim, bias=False)
            self.w_in = None
            self.w_gate = None
            self.w_out = nn.Linear(mlp_dim, d_model, bias=False)
        else:
            self.w_gate_in = None
            self.w_in = nn.Linear(d_model, mlp_dim, bias=False)
            self.w_gate = None
            self.w_out = nn.Linear(mlp_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "swiglu":
            g, v = self.w_gate_in(x).chunk(2, dim=-1)
            return self.w_out(F.silu(g) * v)
        h = self.w_in(x)
        h = F.relu(h).pow(2) if self.activation == "relu2" else F.silu(h)
        return self.w_out(h)


class DoubleGatedShortConv(nn.Module):  # straight from lfm, great and i like it :)
    def __init__(
        self,
        d_model: int,
        kernel_size: int = 7,
        linear_factory: Callable[[int, int], nn.Module] | None = None,
        in_linear_factory: Callable[[int, int], nn.Module] | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        mk_in = in_linear_factory or (lambda i, o: nn.Linear(i, o, bias=False))
        mk_out = linear_factory or (lambda i, o: nn.Linear(i, o, bias=False))
        self.in_proj = mk_in(d_model, 3 * d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=True)
        self.out_proj = mk_out(d_model, d_model)

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        b_gate, c_gate, x_v = self.in_proj(x).chunk(3, dim=-1)
        u = (torch.sigmoid(b_gate) * x_v).transpose(1, 2)
        if doc_ids is not None:
            y = masked_depthwise_conv1d(u, self.dw_conv.weight, self.dw_conv.bias, doc_ids)
        else:
            u_pad = F.pad(u, (self.kernel_size - 1, 0))
            y = self.dw_conv(u_pad)
        y = y.transpose(1, 2) * torch.sigmoid(c_gate)
        return self.out_proj(y)


class HybridAttention(nn.Module): # what it says, hybrid, i use 50% lfm, 25% swa and 25% Global (just like lfm3) (remind me to cite them)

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
        use_mup: bool = True,
        mup_base_head_dim: int = 64,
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
        self.attn_scale = (math.sqrt(mup_base_head_dim) / float(self.head_dim)) if use_mup else (1.0 / math.sqrt(self.head_dim))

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
        self.last_attn_backend: str | None = None

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        attn_mask: torch.Tensor | None = None,
        flex_block_mask=None,
    ) -> torch.Tensor:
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

        q = self.rope.apply(q, position_ids=position_ids)
        k = self.rope.apply(k, position_ids=position_ids)

        use_fa = self.use_flash_attn and x.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
        win = (self.window_size - 1, 0) if self.window_size is not None else (-1, -1)

        if use_fa and doc_ids is not None and _flash_attn_varlen_func is not None:
            self.last_attn_backend = "flash_attn_varlen"
            if cu_seqlens is None or max_seqlen is None:
                cu_seqlens, max_seqlen = _build_cu_seqlens(doc_ids)
            q_fa = q.transpose(1, 2).reshape(B * T, self.n_heads, self.head_dim)
            k_fa = k.transpose(1, 2).reshape(B * T, self.n_kv_heads, self.head_dim)
            v_fa = v.transpose(1, 2).reshape(B * T, self.n_kv_heads, self.head_dim)
            attn_out = _flash_attn_varlen_func(
                q_fa,
                k_fa,
                v_fa,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=self.attn_scale,
                causal=True,
                window_size=win,
            ).view(B, T, self.n_heads, self.head_dim)
        elif use_fa and doc_ids is None and _flash_attn_func is not None:
            self.last_attn_backend = "flash_attn"
            attn_out = _flash_attn_func(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                softmax_scale=self.attn_scale,
                causal=True,
                window_size=win,
            )
        elif flex_block_mask is not None and _flex_attention is not None and x.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            self.last_attn_backend = "flex_attention"
            fa_fn = _get_flex_attention()
            attn_out = fa_fn(
                q,
                k,
                v,
                block_mask=flex_block_mask,
                scale=self.attn_scale,
                enable_gqa=(self.n_kv_heads != self.n_heads),
            ).transpose(1, 2)
        else:
            self.last_attn_backend = "sdpa"
            if self.n_kv_heads != self.n_heads:
                rep = self.n_heads // self.n_kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            if doc_ids is None and self.window_size is None:
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, scale=self.attn_scale)
            else:
                mask = attn_mask if attn_mask is not None else _build_sdpa_mask(T, doc_ids, self.window_size, x.device)
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=self.attn_scale)
            attn_out = attn_out.transpose(1, 2)

        if self.use_head_gating:
            g = torch.sigmoid(self.head_gate(x)).unsqueeze(-1)
            attn_out = attn_out * g

        return self.out_proj(attn_out.reshape(B, T, self.n_heads * self.head_dim))


@torch.compiler.disable
def _sparse_embedding(indices: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Eager Sparse-Embedding-Lookup außerhalb von Inductor (verhindert SparseTensorImpl-InductorError)."""
    return F.embedding(indices, weight, sparse=True)


class UltraMemV2Layer(nn.Module):
    """Vektorisiertes L2-UltraMemV2 (1 Gather für alle Tables, kein Graph-Break-Loop, optional SMFT-Maske)."""

    def __init__(
        self,
        d_model: int,
        keys_sqrt: int = 256,
        num_tables: int = 2,
        top_k: int = 16,
        val_dim: int = 512,
        zero_init_out: bool = False,
        l2_keys: bool = True,
        key_dropout_p: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.keys_sqrt = keys_sqrt
        self.num_tables = num_tables
        self.top_k = top_k
        self.val_dim = val_dim
        self.total_slots = num_tables * keys_sqrt * keys_sqrt
        self.key_dim = max(32, min(128, d_model // 4))
        self.l2_keys = l2_keys
        self.key_dropout_p = float(key_dropout_p)
        self.smft_trainable_mask: torch.Tensor | None = None
        self._capture_indices: bool = False
        self._last_indices: torch.Tensor | None = None
        self._last_weights: torch.Tensor | None = None

        self.q_proj = nn.Linear(d_model, num_tables * 2 * self.key_dim, bias=False)
        k1 = F.normalize(torch.randn(num_tables, keys_sqrt, self.key_dim), dim=-1)
        k2 = F.normalize(torch.randn(num_tables, keys_sqrt, self.key_dim), dim=-1)
        self.keys1 = nn.Parameter(k1 if l2_keys else k1 * (1.0 / math.sqrt(self.key_dim)))
        self.keys2 = nn.Parameter(k2 if l2_keys else k2 * (1.0 / math.sqrt(self.key_dim)))
        self.log_temp = nn.Parameter(torch.full((num_tables,), math.log(10.0)))
        self.values = nn.Parameter(torch.empty(self.total_slots, val_dim).normal_(0.0, 0.02))
        self.out_proj = nn.Linear(val_dim, d_model, bias=False)
        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        N = B * T
        H = self.num_tables
        x_flat = x.reshape(N, self.d_model)
        q = self.q_proj(x_flat).view(N, H, 2, self.key_dim)
        if self.training and self.key_dropout_p > 0.0:
            q = F.dropout(q, p=self.key_dropout_p, training=True)

        q1, q2 = q[:, :, 0, :], q[:, :, 1, :]
        k1, k2 = self.keys1, self.keys2
        if self.l2_keys:
            q1 = F.normalize(q1.float(), dim=-1, eps=1e-6).to(x.dtype)
            q2 = F.normalize(q2.float(), dim=-1, eps=1e-6).to(x.dtype)
            k1 = F.normalize(k1.float(), dim=-1, eps=1e-6).to(x.dtype)
            k2 = F.normalize(k2.float(), dim=-1, eps=1e-6).to(x.dtype)
            temp = self.log_temp.clamp(math.log(1.0), math.log(50.0)).exp().to(x.dtype).view(1, H, 1)
        else:
            temp = None

        s1 = torch.einsum("nhd,hkd->nhk", q1, k1)
        s2 = torch.einsum("nhd,hkd->nhk", q2, k2)
        if temp is not None:
            s1 = s1 * temp
            s2 = s2 * temp

        k_cand = max(16, min(self.keys_sqrt, int(math.ceil(math.sqrt(self.top_k)) * 4)))
        k_final = min(self.top_k, k_cand * k_cand)

        v1, i1 = torch.topk(s1, k=k_cand, dim=-1)
        v2, i2 = torch.topk(s2, k=k_cand, dim=-1)

        grid_s = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(N, H, k_cand * k_cand)
        grid_i = (i1.unsqueeze(-1) * self.keys_sqrt + i2.unsqueeze(-2)).reshape(N, H, k_cand * k_cand)

        top_s, top_pos = torch.topk(grid_s, k=k_final, dim=-1)
        table_offsets = (torch.arange(H, device=x.device) * (self.keys_sqrt * self.keys_sqrt)).view(1, H, 1)
        top_i = torch.gather(grid_i, -1, top_pos) + table_offsets  # (N, H, k_final)

        weights = F.softmax(top_s.float(), dim=-1).to(x.dtype)
        vals = _sparse_embedding(top_i.reshape(N, H * k_final), self.values).view(N, H, k_final, self.val_dim)

        if self.smft_trainable_mask is not None:
            m = self.smft_trainable_mask[top_i].unsqueeze(-1).to(vals.dtype)
            vals = vals * m + vals.detach() - (vals * m).detach()

        if self._capture_indices:
            self._last_indices = top_i.detach()
            self._last_weights = weights.detach()

        out_acc = (weights.unsqueeze(-1) * vals).sum(dim=2).mean(dim=1)
        return self.out_proj(out_acc).view(B, T, self.d_model)


class MinotaurBlock(nn.Module):

    def __init__(self, cfg: BaseMinotaurConfig, mixer_type: str, has_ultramem: bool = False, zero_init_ultramem: bool = False):
        super().__init__()
        self.mixer_type = mixer_type
        self.use_selective_ckpt = cfg.hardware.use_selective_ckpt

        self.ln1 = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)
        self.ln2 = RMSNorm(cfg.d_model, cfg.rms_norm_eps, cfg.hardware.use_fused_ops)

        lin_factory = None
        if cfg.use_cola:
            rank = cfg.cola_rank_override if cfg.cola_rank_override is not None else _round_up_16(int(cfg.d_model * cfg.cola_rank_ratio))
            rr = cfg.cola_rank_override is None
            use_silu = bool(getattr(cfg, "cola_use_silu", False))
            lin_factory = lambda i, o, r=rank, rnd=rr, us=use_silu: CoLALinear(i, o, rank=r, round_rank=rnd, use_silu=us)

        if mixer_type == "conv":
            in_lf = lin_factory if (cfg.use_cola and getattr(cfg, "cola_in_conv", False)) else None
            self.mixer = DoubleGatedShortConv(cfg.d_model, cfg.conv_kernel_size, linear_factory=lin_factory, in_linear_factory=in_lf)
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
                use_mup=cfg.use_mup,
                mup_base_head_dim=cfg.mup_base_head_dim,
                linear_factory=lin_factory,
            )

        self.mlp = ReLU2MLP(
            cfg.d_model,
            cfg.mlp_dim,
            cfg.activation,
            cfg.use_cola,
            cfg.cola_rank_ratio,
            cola_rank_override=cfg.cola_rank_override,
            cola_use_silu=bool(getattr(cfg, "cola_use_silu", False)),
        )
        self.ultramem = (
            UltraMemV2Layer(
                d_model=cfg.d_model,
                keys_sqrt=cfg.ultramem_keys_sqrt,
                num_tables=cfg.ultramem_num_tables,
                top_k=cfg.ultramem_top_k,
                val_dim=cfg.ultramem_val_dim,
                zero_init_out=zero_init_ultramem,
                l2_keys=bool(getattr(cfg, "ultramem_l2_keys", True)),
                key_dropout_p=float(getattr(cfg, "ultramem_key_dropout", 0.0)),
            )
            if has_ultramem
            else None
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        attn_mask: torch.Tensor | None = None,
        flex_block_mask=None,
        run_ultramem: bool = True,
    ) -> torch.Tensor:
        if self.mixer_type == "conv":
            m_out = self.mixer(self.ln1(x), doc_ids=doc_ids)
        else:
            m_out = self.mixer(
                self.ln1(x),
                doc_ids=doc_ids,
                position_ids=position_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                attn_mask=attn_mask,
                flex_block_mask=flex_block_mask,
            )
        h = x + m_out
        h_n = self.ln2(h)
        ffn_out = self.mlp(h_n)
        if self.ultramem is not None and run_ultramem:
            ffn_out = ffn_out + self.ultramem(h_n)
        return h + ffn_out

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        attn_mask: torch.Tensor | None = None,
        flex_block_mask=None,
        run_ultramem: bool = True,
    ) -> torch.Tensor:
        if self.training and self.use_selective_ckpt and torch.is_grad_enabled():
            return ckpt_fn(self._forward_impl, x, doc_ids, position_ids, cu_seqlens, max_seqlen, attn_mask, flex_block_mask, run_ultramem, use_reentrant=False)
        return self._forward_impl(x, doc_ids, position_ids, cu_seqlens, max_seqlen, attn_mask, flex_block_mask, run_ultramem)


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
                is_res_out = (
                    name.endswith(".out_proj")
                    or name.endswith(".w_out")
                    or name.endswith(".out_proj.up")
                    or name.endswith(".w_out.up")
                )
                std = std_hidden * res_scale if is_res_out else std_hidden
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None and "head_gate" not in name:
                    nn.init.zeros_(mod.bias)

    def forward(self, input_ids: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        h = self.tok_emb(input_ids)
        B, T = input_ids.shape
        position_ids = _build_position_ids(doc_ids) if doc_ids is not None else None
        cu_seqlens, max_seqlen = None, None
        global_mask, swa_mask = None, None
        flex_global, flex_swa = None, None

        use_fa_varlen = (
            self.cfg.hardware.use_flash_attn
            and _flash_attn_varlen_func is not None
            and doc_ids is not None
            and input_ids.is_cuda
            and h.dtype in (torch.float16, torch.bfloat16)
        )
        use_fa_std = (
            self.cfg.hardware.use_flash_attn
            and _flash_attn_func is not None
            and doc_ids is None
            and input_ids.is_cuda
            and h.dtype in (torch.float16, torch.bfloat16)
        )
        has_swa = any(blk.mixer_type == "swa" for blk in self.layers)

        if use_fa_varlen:
            cu_seqlens, max_seqlen = _build_cu_seqlens(doc_ids)
        elif not use_fa_std:
            if (
                _flex_attention is not None
                and input_ids.is_cuda
                and h.dtype in (torch.float16, torch.bfloat16)
                and T >= 128
                and (doc_ids is not None or has_swa)
            ):
                if doc_ids is not None:
                    flex_global = _build_flex_block_mask(doc_ids, B, T, None, input_ids.device)
                if has_swa:
                    flex_swa = _build_flex_block_mask(doc_ids, B, T, self.cfg.swa_window, input_ids.device)
            else:
                if doc_ids is not None:
                    global_mask = _build_sdpa_mask(T, doc_ids, None, input_ids.device)
                if has_swa:
                    swa_mask = _build_sdpa_mask(T, doc_ids, self.cfg.swa_window, input_ids.device)

        for blk in self.layers:
            blk_mask = swa_mask if blk.mixer_type == "swa" else global_mask
            blk_flex = flex_swa if blk.mixer_type == "swa" else flex_global
            h = blk(
                h,
                doc_ids=doc_ids,
                position_ids=position_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                attn_mask=blk_mask,
                flex_block_mask=blk_flex,
            )
        h = self.ln_f(h)
        if self.cfg.use_mup:
            h = h * (float(self.cfg.mup_base_width) / float(self.cfg.d_model))
        return h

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
