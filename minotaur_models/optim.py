"""Produktions-Optimizer & Schedule (Exp 1a-Fix):
- Pure BF16 + Stochastic Rounding
- 8-bit Muon (2D-Backbone) + sqrt(v) 8-bit AdamW (1D/Embeddings) + Sparse Row-Adafactor (UltraMemV2)
- LOMO Fused Backward-Optimizer Hook (0 MB globale Gradienten)
- WSD-Schedule + FP32 CPU-offloaded EMA (update_every=10)
"""
# no clue, i hate optimizers, alltho they are cool. i hope gemini cooked here. but the experiments ran fine, i am gonna let some other model check this cause non of my friends even know what pytorch is :(
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def _fp32_to_bf16_sr_impl(x: torch.Tensor) -> torch.Tensor:
    """Konvertiert FP32 -> BF16 mittels unverzerrtem Stochastic Rounding auf GPU."""
    if x.dtype != torch.float32:
        x = x.float()
    bits = x.view(torch.int32)
    rand_bits = torch.randint(0, 0x10000, x.shape, device=x.device, dtype=torch.int32)
    is_finite = (bits & 0x7F800000) != 0x7F800000
    rounded = torch.where(is_finite, (bits + rand_bits) & ~0xFFFF, bits & ~0xFFFF)
    return rounded.view(torch.float32).to(torch.bfloat16)


def _quantize_blockwise_int8_impl(x: torch.Tensor, block_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Blockweise symmetrische INT8-Quantisierung mit FP32-Scales."""
    flat = x.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=x.device, dtype=x.dtype)])
    blocks = flat.view(-1, block_size).float()
    scales = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    q = torch.round(blocks / scales).clamp(-127, 127).to(torch.int8)
    return q, scales.squeeze(1).to(torch.float32)


def _dequantize_blockwise_int8_impl(
    q: torch.Tensor,
    scales: torch.Tensor,
    numel: int,
) -> torch.Tensor:
    deq = (q.float() * scales.float().unsqueeze(1)).reshape(-1)
    return deq[:numel]


def _newton_schulz_5_impl(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Muon 5-Step Quintic Newton-Schulz Orthogonalisierung."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X


def _polar_express_5_impl(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Polar Express 5-Step Minimax Polar-Decomposition (Amsel et al. 2025)."""
    coeffs = (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    )
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    X = X / (X.norm() * 1.02 + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X


_COMPILED_OPS: dict[str, object] = {}


def _get_compiled_op(name: str, fn, use_compile: bool):
    if not use_compile or not torch.cuda.is_available():
        return fn
    if name not in _COMPILED_OPS:
        _COMPILED_OPS[name] = torch.compile(fn, dynamic=True)
    return _COMPILED_OPS[name]


def fp32_to_bf16_sr(x: torch.Tensor, use_compile: bool = False) -> torch.Tensor:
    fn = _get_compiled_op("sr", _fp32_to_bf16_sr_impl, use_compile and x.is_cuda)
    return fn(x)


def quantize_blockwise_int8(x: torch.Tensor, block_size: int = 256, use_compile: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    fn = _get_compiled_op("q8", _quantize_blockwise_int8_impl, use_compile and x.is_cuda)
    return fn(x, block_size)


def dequantize_blockwise_int8(
    q: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: torch.Size,
    dtype: torch.dtype = torch.float32,
    use_compile: bool = False,
) -> torch.Tensor:
    fn = _get_compiled_op("dq8", _dequantize_blockwise_int8_impl, use_compile and q.is_cuda)
    return fn(q, scales, math.prod(orig_shape)).view(orig_shape).to(dtype)


def newton_schulz_5(G: torch.Tensor, steps: int = 5, use_compile: bool = False) -> torch.Tensor:
    fn = _get_compiled_op("ns5", _newton_schulz_5_impl, use_compile and G.is_cuda)
    return fn(G, steps)


def polar_express_5(G: torch.Tensor, steps: int = 5, use_compile: bool = False) -> torch.Tensor:
    fn = _get_compiled_op("pe5", _polar_express_5_impl, use_compile and G.is_cuda)
    return fn(G, steps)


def _is_muon_candidate(name: str, param: nn.Parameter) -> bool:
    if param.ndim != 2:
        return False
    excluded = ("tok_emb", "lm_head", "ultramem", "router", "loop_emb", "step_emb")
    if any(ex in name for ex in excluded):
        return False
    return min(param.shape) >= 32


def _is_ultramem_table(name: str, param: nn.Parameter) -> bool:
    return "ultramem" in name and "values" in name and param.ndim == 2


def _is_loop_adapter(name: str) -> bool:
    return any(
        k in name
        for k in ("loop_gate", "inject_gate", "yoco_gate", "mor_router", "step_emb", "loop_norms", "yoco_conv", "yoco_ln")
    )


class Muon8BitOptimizer:
    """8-bit Muon (2D-Matrizen) + sqrt(v) 8-bit AdamW (1D/Embed) + Sparse Row-Adafactor (UltraMemV2)."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 3e-4,
        muon_lr: float = 0.01,
        weight_decay: float = 0.1,
        muon_weight_decay: float = 0.1,
        muon_use_polar_express: bool = True,
        muon_cautious_wd: bool = True,
        muon_fp32_momentum: bool = True,
        ultramem_value_lr_mult: float = 8.0,
        pure_bf16_sr: bool = True,
        momentum: float = 0.95,
        block_size: int = 256,
        use_compile: bool = True,
        mup_width_scale: float = 1.0,
        backbone_lr_scale: float = 1.0,
        adapter_lr_mult: float = 1.0,
    ):
        self.lr = lr
        self.muon_lr = muon_lr
        self.weight_decay = weight_decay
        self.muon_weight_decay = muon_weight_decay
        self.muon_use_polar_express = muon_use_polar_express
        self.muon_cautious_wd = muon_cautious_wd
        self.muon_fp32_momentum = muon_fp32_momentum
        self.ultramem_value_lr_mult = ultramem_value_lr_mult
        self.pure_bf16_sr = pure_bf16_sr
        self.momentum = momentum
        self.block_size = block_size
        self.use_compile = use_compile
        self.mup_width_scale = mup_width_scale
        self.backbone_lr_scale = backbone_lr_scale
        self.adapter_lr_mult = adapter_lr_mult
        self.named_params: list[tuple[str, nn.Parameter]] = [(n, p) for n, p in named_params if p.requires_grad]
        self.param_to_name: dict[int, str] = {id(p): n for n, p in self.named_params}
        self.state: dict[int, dict] = {}
        self.global_step: int = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.named_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def _apply_update_to_param(
        self,
        p: nn.Parameter,
        update_fp32: torch.Tensor,
        eff_lr: float,
        wd: float,
        cautious_wd: bool = False,
    ) -> None:
        with torch.no_grad():
            chunk_elems = 4_000_000
            if p.numel() <= chunk_elems:
                p_fp32 = p.data.float()
                if wd > 0.0:
                    if cautious_wd:
                        mask = (update_fp32 * p_fp32) > 0
                        p_fp32.sub_(p_fp32 * mask.to(p_fp32.dtype), alpha=eff_lr * wd)
                    else:
                        p_fp32.mul_(1.0 - eff_lr * wd)
                p_fp32.add_(update_fp32, alpha=-eff_lr)
                if self.pure_bf16_sr and p.dtype == torch.bfloat16:
                    p.data.copy_(fp32_to_bf16_sr(p_fp32, use_compile=self.use_compile))
                else:
                    p.data.copy_(p_fp32.to(p.dtype))
                return

            p_flat = p.data.view(-1)
            u_flat = update_fp32.view(-1)
            for start in range(0, p_flat.numel(), chunk_elems):
                end = min(start + chunk_elems, p_flat.numel())
                c_fp32 = p_flat[start:end].float()
                u_c = u_flat[start:end]
                if wd > 0.0:
                    if cautious_wd:
                        mask = (u_c * c_fp32) > 0
                        c_fp32.sub_(c_fp32 * mask.to(c_fp32.dtype), alpha=eff_lr * wd)
                    else:
                        c_fp32.mul_(1.0 - eff_lr * wd)
                c_fp32.add_(u_c, alpha=-eff_lr)
                if self.pure_bf16_sr and p.dtype == torch.bfloat16:
                    p_flat[start:end].copy_(fp32_to_bf16_sr(c_fp32, use_compile=self.use_compile))
                else:
                    p_flat[start:end].copy_(c_fp32.to(p.dtype))

    def _step_adamw_8bit(
        self,
        p: nn.Parameter,
        grad: torch.Tensor,
        eff_lr: float,
        row_factor: bool = False,
        wd: float | None = None,
    ) -> None:
        eff_wd = self.weight_decay if wd is None else float(wd)
        pid = id(p)
        st = self.state.setdefault(pid, {"step": 0})
        st["step"] += 1
        t = st["step"]
        beta1, beta2, eps = 0.9, 0.95, 1e-8

        if row_factor:
            if "v_row" not in st:
                st["v_row"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
            v_row = st["v_row"]
            with torch.no_grad():
                row_chunk = 16_384
                if grad.is_sparse:
                    g_sp = grad.coalesce()
                    active_rows = g_sp.indices()[0]
                    if active_rows.numel() == 0:
                        return
                    g_vals = g_sp.values()
                    for s_i in range(0, active_rows.numel(), row_chunk):
                        idx = active_rows[s_i : s_i + row_chunk]
                        g_sub = g_vals[s_i : s_i + row_chunk].float()
                        row_sq = g_sub.pow(2).mean(dim=1)
                        prev_vr = v_row.index_select(0, idx)
                        vr_sub = torch.where(prev_vr == 0.0, row_sq, prev_vr * beta2 + row_sq * (1.0 - beta2))
                        v_row.index_copy_(0, idx, vr_sub)
                        upd = (g_sub / (vr_sub.unsqueeze(1).sqrt() + eps)).clamp(-10.0, 10.0)
                        p_sub = p.data.index_select(0, idx).float()
                        if eff_wd > 0.0:
                            p_sub.mul_(1.0 - eff_lr * eff_wd)
                        p_sub.add_(upd, alpha=-eff_lr)
                        if self.pure_bf16_sr and p.dtype == torch.bfloat16:
                            p.data.index_copy_(0, idx, fp32_to_bf16_sr(p_sub, use_compile=self.use_compile))
                        else:
                            p.data.index_copy_(0, idx, p_sub.to(p.dtype))
                    return

                active_rows = torch.nonzero(grad.abs().amax(dim=1) > 0, as_tuple=False).squeeze(-1)
                if active_rows.numel() == 0:
                    return
                for s_i in range(0, active_rows.numel(), row_chunk):
                    idx = active_rows[s_i : s_i + row_chunk]
                    g_sub = grad.index_select(0, idx).float()
                    row_sq = g_sub.pow(2).mean(dim=1)
                    prev_vr = v_row.index_select(0, idx)
                    vr_sub = torch.where(prev_vr == 0.0, row_sq, prev_vr * beta2 + row_sq * (1.0 - beta2))
                    v_row.index_copy_(0, idx, vr_sub)
                    upd = (g_sub / (vr_sub.unsqueeze(1).sqrt() + eps)).clamp(-10.0, 10.0)
                    p_sub = p.data.index_select(0, idx).float()
                    if eff_wd > 0.0:
                        p_sub.mul_(1.0 - eff_lr * eff_wd)
                    p_sub.add_(upd, alpha=-eff_lr)
                    if self.pure_bf16_sr and p.dtype == torch.bfloat16:
                        p.data.index_copy_(0, idx, fp32_to_bf16_sr(p_sub, use_compile=self.use_compile))
                    else:
                        p.data.index_copy_(0, idx, p_sub.to(p.dtype))
            return

        # Gechunktes 8-bit AdamW für große Tensoren (z. B. tok_emb bei 3B -> ~64 MB statt ~1.65 GB Peak)
        if p.numel() > 16_000_000 and not grad.is_sparse:
            n_elems = p.numel()
            n_blocks = (n_elems + self.block_size - 1) // self.block_size
            if "m_q" not in st:
                st["m_q"] = torch.zeros((n_blocks, self.block_size), device=p.device, dtype=torch.int8)
                st["m_s"] = torch.ones((n_blocks,), device=p.device, dtype=torch.float32) * 1e-12
                st["v_q"] = torch.zeros((n_blocks, self.block_size), device=p.device, dtype=torch.int8)
                st["v_s"] = torch.ones((n_blocks,), device=p.device, dtype=torch.float32) * 1e-12
            p_flat = p.data.view(-1)
            g_flat = grad.reshape(-1)
            chunk_blocks = 16_384
            bc1 = 1.0 - beta1**t
            bc2 = 1.0 - beta2**t
            with torch.no_grad():
                for b0 in range(0, n_blocks, chunk_blocks):
                    b1 = min(b0 + chunk_blocks, n_blocks)
                    e0 = b0 * self.block_size
                    e1 = min(b1 * self.block_size, n_elems)
                    g_c = g_flat[e0:e1].float()
                    m_c = dequantize_blockwise_int8(st["m_q"][b0:b1], st["m_s"][b0:b1], g_c.shape, torch.float32, use_compile=self.use_compile)
                    v_sqrt_c = dequantize_blockwise_int8(st["v_q"][b0:b1], st["v_s"][b0:b1], g_c.shape, torch.float32, use_compile=self.use_compile)
                    v_c = v_sqrt_c.pow(2)
                    m_c.mul_(beta1).add_(g_c, alpha=1.0 - beta1)
                    v_c.mul_(beta2).addcmul_(g_c, g_c, value=1.0 - beta2)
                    mq, ms = quantize_blockwise_int8(m_c, self.block_size, use_compile=self.use_compile)
                    vq, vs = quantize_blockwise_int8(v_c.clamp(min=0.0).sqrt(), self.block_size, use_compile=self.use_compile)
                    st["m_q"][b0:b1].copy_(mq)
                    st["m_s"][b0:b1].copy_(ms)
                    st["v_q"][b0:b1].copy_(vq)
                    st["v_s"][b0:b1].copy_(vs)
                    upd_c = ((m_c / bc1) / ((v_c / bc2).sqrt() + eps)).clamp(-10.0, 10.0)
                    p_c = p_flat[e0:e1].float()
                    if eff_wd > 0.0:
                        p_c.mul_(1.0 - eff_lr * eff_wd)
                    p_c.add_(upd_c, alpha=-eff_lr)
                    if self.pure_bf16_sr and p.dtype == torch.bfloat16:
                        p_flat[e0:e1].copy_(fp32_to_bf16_sr(p_c, use_compile=self.use_compile))
                    else:
                        p_flat[e0:e1].copy_(p_c.to(p.dtype))
            return

        g = grad.to_dense().float() if grad.is_sparse else grad.float()
        if "m_q" not in st:
            m = torch.zeros_like(g)
            v = torch.zeros_like(g)
        else:
            m = dequantize_blockwise_int8(st["m_q"], st["m_s"], p.shape, torch.float32, use_compile=self.use_compile)
            v_sqrt = dequantize_blockwise_int8(st["v_q"], st["v_s"], p.shape, torch.float32, use_compile=self.use_compile)
            v = v_sqrt.pow(2)

        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

        st["m_q"], st["m_s"] = quantize_blockwise_int8(m, self.block_size, use_compile=self.use_compile)
        # sqrt(v) in INT8 speichern verhindert v->0 Underflow auf spärlichen Embeddings
        st["v_q"], st["v_s"] = quantize_blockwise_int8(v.clamp(min=0.0).sqrt(), self.block_size, use_compile=self.use_compile)

        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        upd = (m_hat / (v_hat.sqrt() + eps)).clamp(-10.0, 10.0)
        self._apply_update_to_param(p, upd, eff_lr, eff_wd)

    def step_single_param(self, p: nn.Parameter, grad: torch.Tensor, lr_scale: float = 1.0) -> None:
        name = self.param_to_name.get(id(p), "")
        is_adapter = _is_loop_adapter(name)
        group_mult = self.adapter_lr_mult if is_adapter else self.backbone_lr_scale

        if _is_ultramem_table(name, p) or (grad.is_sparse and name.endswith("values")):
            self._step_adamw_8bit(
                p,
                grad,
                eff_lr=self.lr * self.ultramem_value_lr_mult * self.backbone_lr_scale * lr_scale,
                row_factor=True,
                wd=0.0,
            )
            return
        if not _is_muon_candidate(name, p):
            if is_adapter:
                eff_lr = self.lr * self.adapter_lr_mult * lr_scale
            else:
                is_hidden_matrix = (p.ndim == 2) and not any(
                    k in name for k in ("tok_emb", "lm_head", "ln", "norm", "head_gate", "ultramem", "dw_conv")
                )
                mup_mult = self.mup_width_scale if is_hidden_matrix else 1.0
                eff_lr = self.lr * mup_mult * self.backbone_lr_scale * lr_scale
            wd = 0.0 if ("tok_emb" in name or "lm_head" in name or "ultramem" in name or p.ndim < 2) else self.weight_decay
            self._step_adamw_8bit(p, grad, eff_lr=eff_lr, row_factor=False, wd=wd)
            return

        pid = id(p)
        st = self.state.setdefault(pid, {"step": 0})
        st["step"] += 1
        g = grad.to_dense().float() if grad.is_sparse else grad.float()
        if self.muon_fp32_momentum:
            if "buf" not in st:
                st["buf"] = torch.zeros_like(g)
            buf = st["buf"]
            buf.mul_(self.momentum).add_(g)
        else:
            if "buf_q" not in st:
                buf = torch.zeros_like(g)
            else:
                buf = dequantize_blockwise_int8(st["buf_q"], st["buf_s"], p.shape, torch.float32, use_compile=self.use_compile)
            buf.mul_(self.momentum).add_(g)
            st["buf_q"], st["buf_s"] = quantize_blockwise_int8(buf, self.block_size, use_compile=self.use_compile)

        nesterov = g + self.momentum * buf
        ortho_fn = polar_express_5 if self.muon_use_polar_express else newton_schulz_5
        ortho = ortho_fn(nesterov, steps=5, use_compile=self.use_compile).float()
        # Spektrales muP ohne max(1.0)-Clamp: skaliert down-Matrizen korrekt herunter
        aspect = (p.shape[0] / p.shape[1]) ** 0.5
        self._apply_update_to_param(
            p,
            ortho * aspect,
            eff_lr=self.muon_lr * group_mult * lr_scale,
            wd=self.muon_weight_decay,
            cautious_wd=self.muon_cautious_wd,
        )

    def step(self, lr_scale: float = 1.0) -> None:
        self.global_step += 1
        for _, p in self.named_params:
            if p.grad is not None:
                self.step_single_param(p, p.grad, lr_scale=lr_scale)

    def state_memory_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for val in st.values():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        return total

    def state_dict(self) -> dict:
        named_state = {}
        for name, p in self.named_params:
            pid = id(p)
            if pid in self.state:
                named_state[name] = {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in self.state[pid].items()
                }
        return {"global_step": self.global_step, "state": named_state}

    def load_state_dict(self, payload: dict) -> None:
        self.global_step = int(payload.get("global_step", 0))
        named_state = payload.get("state", {})
        self.state.clear()
        for name, p in self.named_params:
            if name in named_state:
                self.state[id(p)] = {
                    k: (v.to(device=p.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in named_state[name].items()
                }


class StandardAdamWWrapper:
    def __init__(self, named_params: Iterable[tuple[str, nn.Parameter]], lr: float = 3e-4, weight_decay: float = 0.01):
        params = [p for _, p in named_params if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
        self.base_lr = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.opt.zero_grad(set_to_none=set_to_none)

    def step(self, lr_scale: float = 1.0) -> None:
        for pg in self.opt.param_groups:
            pg["lr"] = self.base_lr * lr_scale
        self.opt.step()

    def state_memory_bytes(self) -> int:
        total = 0
        for st in self.opt.state.values():
            for val in st.values():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        return total

    def state_dict(self) -> dict:
        return self.opt.state_dict()

    def load_state_dict(self, payload: dict) -> None:
        self.opt.load_state_dict(payload)


class LOMOFusedHookController:
    """Fused Backward-Optimizer Hook (0 MB globale Gradienten, ohne CUDA-CPU-Sync pro Parameter)."""

    def __init__(self, optimizer: Muon8BitOptimizer, grad_accum_steps: int = 1, grad_clip: float = 1.0):
        self.optimizer = optimizer
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.grad_clip = grad_clip
        self.active = False
        self.current_lr_scale = 1.0
        self._accum_counts: dict[int, int] = {}
        self._handles: list = []
        self.last_grad_norm_sq: torch.Tensor | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        for _, p in self.optimizer.named_params:
            if not p.requires_grad:
                continue
            pid = id(p)
            self._accum_counts[pid] = 0

            def _make_hook(param: nn.Parameter, param_id: int):
                def _hook(p_inner: nn.Parameter) -> None:
                    if not self.active or p_inner.grad is None:
                        return
                    self._accum_counts[param_id] += 1
                    if self._accum_counts[param_id] < self.grad_accum_steps:
                        return
                    self._accum_counts[param_id] = 0
                    # Hinweis: loss wird bereits in train.py durch grad_accum_steps geteilt!
                    g = p_inner.grad
                    if self.last_grad_norm_sq is None or self.last_grad_norm_sq.device != g.device:
                        self.last_grad_norm_sq = torch.zeros((), device=g.device, dtype=torch.float32)

                    if g.is_sparse:
                        g = g.coalesce()
                        g_vals = g.values()
                        gnorm_sq = torch.linalg.vector_norm(g_vals, dtype=torch.float32).square()
                        self.last_grad_norm_sq.add_(gnorm_sq)
                        if self.grad_clip > 0.0:
                            scale = (self.grad_clip / (gnorm_sq.sqrt() + 1e-8)).clamp(max=1.0).to(g_vals.dtype)
                            g = torch.sparse_coo_tensor(
                                g.indices(),
                                g_vals * scale,
                                g.size(),
                                device=g.device,
                                dtype=g.dtype,
                                check_invariants=False,
                            )
                    else:
                        gnorm_sq = torch.linalg.vector_norm(g, dtype=torch.float32).square()
                        self.last_grad_norm_sq.add_(gnorm_sq)
                        if self.grad_clip > 0.0:
                            scale = (self.grad_clip / (gnorm_sq.sqrt() + 1e-8)).clamp(max=1.0).to(g.dtype)
                            g = g * scale

                    self.optimizer.step_single_param(param, g, lr_scale=self.current_lr_scale)
                    p_inner.grad = None

                return _hook

            self._handles.append(p.register_post_accumulate_grad_hook(_make_hook(p, pid)))

    def begin_step(self, lr_scale: float) -> None:
        self.active = True
        self.current_lr_scale = lr_scale
        for pid in self._accum_counts:
            self._accum_counts[pid] = 0
        if self.last_grad_norm_sq is not None:
            self.last_grad_norm_sq.zero_()

    def end_step(self) -> float:
        self.active = False
        self.optimizer.global_step += 1
        for _, p in self.optimizer.named_params:
            if p.grad is not None:
                p.grad = None
        if self.last_grad_norm_sq is None:
            return 0.0
        return math.sqrt(float(self.last_grad_norm_sq.item()))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def clip_grad_norm_with_sparse(parameters: Iterable[nn.Parameter], max_norm: float) -> float:
    """Global-Norm-Clipping, das auch uncoalesced COO-Gradienten (UltraMemV2) korrekt unterstützt."""
    params_with_grad = [p for p in parameters if p.grad is not None]
    if not params_with_grad:
        return 0.0
    device = params_with_grad[0].grad.device
    total_sq = torch.zeros((), device=device, dtype=torch.float32)
    for p in params_with_grad:
        g = p.grad
        if g.is_sparse:
            g = g.coalesce()
            p.grad = g
            vals = g.values()
        else:
            vals = g
        total_sq.add_(torch.linalg.vector_norm(vals, dtype=torch.float32).square())
    total_norm = float(total_sq.sqrt().item())
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-8)
        for p in params_with_grad:
            g = p.grad
            if g.is_sparse:
                g._values().mul_(scale)
            else:
                g.mul_(scale)
    return total_norm


class WSDScheduler:
    """Warmup-Stable-Decay Learning-Rate-Schedule."""

    def __init__(
        self,
        total_steps: int,
        warmup_frac: float = 0.05,
        decay_frac: float = 0.10,
        min_lr_ratio: float = 0.05,
        enabled: bool = True,
    ):
        self.total_steps = max(1, total_steps)
        self.warmup_frac = max(1e-4, warmup_frac)
        self.decay_start = max(self.warmup_frac, 1.0 - decay_frac)
        self.min_lr_ratio = min_lr_ratio
        self.enabled = enabled

    def get_lr_scale_by_progress(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        if p < self.warmup_frac:
            return max(0.05, p / self.warmup_frac)
        if not self.enabled:
            c_prog = (p - self.warmup_frac) / max(1e-4, 1.0 - self.warmup_frac)
            return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * c_prog))
        if p < self.decay_start:
            return 1.0
        d_prog = (p - self.decay_start) / max(1e-4, 1.0 - self.decay_start)
        return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * d_prog))


def _copy_gpu_to_cpu_fp32_chunked(src: torch.Tensor, chunk_elems: int = 16_000_000) -> torch.Tensor:
    """Kopiert erst BF16 -> CPU und konvertiert erst auf CPU nach FP32 (verhindert GPU-VRAM-Spikes)."""
    if src.numel() <= chunk_elems or src.ndim == 0:
        return src.detach().cpu().float()
    out = torch.empty(src.shape, device="cpu", dtype=torch.float32)
    row_elems = max(1, math.prod(src.shape[1:]))
    rows_per_chunk = max(1, chunk_elems // row_elems)
    for start in range(0, src.shape[0], rows_per_chunk):
        end = min(start + rows_per_chunk, src.shape[0])
        out[start:end].copy_(src[start:end].detach().cpu())
    return out


def _ema_update_cpu_chunked(shadow: torch.Tensor, src: torch.Tensor, decay: float, chunk_elems: int = 16_000_000) -> None:
    """Aktualisiert CPU-FP32-EMA ohne GPU-FP32-Kopie (halber PCIe-Traffic)."""
    if src.numel() <= chunk_elems or src.ndim == 0:
        src_cpu = src.detach().cpu().float()
        shadow.mul_(decay).add_(src_cpu, alpha=1.0 - decay)
        return
    row_elems = max(1, math.prod(src.shape[1:]))
    rows_per_chunk = max(1, chunk_elems // row_elems)
    for start in range(0, src.shape[0], rows_per_chunk):
        end = min(start + rows_per_chunk, src.shape[0])
        s_cpu = src[start:end].detach().cpu().float()
        shadow[start:end].mul_(decay).add_(s_cpu, alpha=1.0 - decay)


def _copy_cpu_to_param_chunked(dst: torch.Tensor, src_cpu: torch.Tensor, chunk_elems: int = 16_000_000) -> None:
    if dst.numel() <= chunk_elems or dst.ndim == 0:
        dst.copy_(src_cpu.to(device=dst.device, dtype=dst.dtype))
        return
    row_elems = max(1, math.prod(dst.shape[1:]))
    rows_per_chunk = max(1, chunk_elems // row_elems)
    for start in range(0, dst.shape[0], rows_per_chunk):
        end = min(start + rows_per_chunk, dst.shape[0])
        dst[start:end].copy_(src_cpu[start:end].to(dtype=dst.dtype).to(device=dst.device))


class ModelEMA:
    """CPU-offloaded FP32 EMA-Shadow-Weights (0 MB GPU-VRAM-Overhead)."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.995,
        offload_to_cpu: bool = True,
        update_every: int = 10,
        skip_ultramem: bool = True,
    ):
        self.decay = decay
        self.offload_to_cpu = offload_to_cpu
        self.update_every = max(1, int(update_every))
        self.skip_ultramem = skip_ultramem
        self._calls = 0
        self.shadow: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                if skip_ultramem and ("ultramem" in name):
                    continue
                if offload_to_cpu:
                    self.shadow[name] = _copy_gpu_to_cpu_fp32_chunked(p)
                else:
                    self.shadow[name] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self._calls += 1
        if self._calls % self.update_every != 0:
            return
        d = self.decay ** self.update_every
        for name, p in model.named_parameters():
            if name not in self.shadow:
                continue
            if self.offload_to_cpu:
                _ema_update_cpu_chunked(self.shadow[name], p, d)
            else:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                backup[name] = p.detach().cpu().clone() if self.offload_to_cpu else p.detach().clone()
                if self.offload_to_cpu:
                    _copy_cpu_to_param_chunked(p.data, self.shadow[name])
                else:
                    p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, p in model.named_parameters():
            if name in backup:
                if self.offload_to_cpu:
                    _copy_cpu_to_param_chunked(p.data, backup[name])
                else:
                    p.data.copy_(backup[name])

    def state_dict(self) -> dict:
        return {"calls": self._calls, "shadow": self.shadow}

    def load_state_dict(self, payload: dict) -> None:
        self._calls = int(payload.get("calls", 0))
        loaded = payload.get("shadow", {})
        for name, t in loaded.items():
            if name in self.shadow:
                self.shadow[name].copy_(t.to(device=self.shadow[name].device, dtype=self.shadow[name].dtype))


def build_optimizer(model: nn.Module, cfg) -> tuple[object, LOMOFusedHookController | None]:
    named = list(model.named_parameters())
    pure_sr = cfg.hardware.precision_mode == "pure_bf16_sr"

    if cfg.optimizer_type == "adamw":
        return StandardAdamWWrapper(named, lr=cfg.lr, weight_decay=cfg.weight_decay), None

    mup_scale = (float(cfg.mup_base_width) / float(cfg.d_model)) if getattr(cfg, "use_mup", False) else 1.0
    is_run2 = getattr(cfg, "model_variant", "") == "run2"
    backbone_lr_scale = (
        float(getattr(cfg, "upcycle_backbone_lr_scale", 0.25))
        if (is_run2 and getattr(cfg, "upcycle_from", None))
        else 1.0
    )
    adapter_lr_mult = float(getattr(cfg, "loop_adapter_lr_mult", 5.0)) if is_run2 else 1.0
    opt = Muon8BitOptimizer(
        named,
        lr=cfg.lr,
        muon_lr=cfg.muon_lr,
        weight_decay=cfg.weight_decay,
        muon_weight_decay=float(getattr(cfg, "muon_weight_decay", 0.1)),
        muon_use_polar_express=bool(getattr(cfg, "muon_use_polar_express", True)),
        muon_cautious_wd=bool(getattr(cfg, "muon_cautious_wd", True)),
        muon_fp32_momentum=bool(getattr(cfg, "muon_fp32_momentum", True)),
        ultramem_value_lr_mult=float(getattr(cfg, "ultramem_value_lr_mult", 8.0)),
        pure_bf16_sr=pure_sr,
        use_compile=cfg.hardware.use_compile,
        mup_width_scale=mup_scale,
        backbone_lr_scale=backbone_lr_scale,
        adapter_lr_mult=adapter_lr_mult,
    )
    lomo = (
        LOMOFusedHookController(opt, grad_accum_steps=cfg.grad_accum_steps, grad_clip=cfg.grad_clip)
        if cfg.hardware.use_lomo_hook
        else None
    )
    return opt, lomo
