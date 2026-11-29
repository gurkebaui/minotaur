"""Fused Triton-Kernels für speicher- und bandbreiteneffizientes Training auf RTX 4060 Ti & H100."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _masked_dw_conv1d_fwd_kernel(
        u_ptr,
        w_ptr,
        b_ptr,
        doc_ptr,
        y_ptr,
        D: tl.constexpr,
        T: tl.constexpr,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bd = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = bd // D
        d = bd % D

        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = t < T
        doc_t = tl.load(doc_ptr + b * T + t, mask=m_t, other=-1)

        acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        if HAS_BIAS:
            acc += tl.load(b_ptr + d).to(tl.float32)

        base_u = bd * T
        base_doc = b * T
        for k in tl.static_range(0, K):
            src_t = t - k
            m_src = m_t & (src_t >= 0)
            doc_src = tl.load(doc_ptr + base_doc + src_t, mask=m_src, other=-2)
            valid = m_src & (doc_src == doc_t)
            u_val = tl.load(u_ptr + base_u + src_t, mask=valid, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + d * K + (K - 1 - k)).to(tl.float32)
            acc += u_val * w_val

        tl.store(y_ptr + base_u + t, acc, mask=m_t)

    @triton.jit
    def _masked_dw_conv1d_bwd_u_kernel(
        gy_ptr,
        w_ptr,
        doc_ptr,
        gu_ptr,
        D: tl.constexpr,
        T: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bd = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = bd // D
        d = bd % D

        s = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_s = s < T
        doc_s = tl.load(doc_ptr + b * T + s, mask=m_s, other=-1)

        acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        base_u = bd * T
        base_doc = b * T
        for k in tl.static_range(0, K):
            dst_t = s + k
            m_dst = m_s & (dst_t < T)
            doc_dst = tl.load(doc_ptr + base_doc + dst_t, mask=m_dst, other=-2)
            valid = m_dst & (doc_dst == doc_s)
            gy_val = tl.load(gy_ptr + base_u + dst_t, mask=valid, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + d * K + (K - 1 - k)).to(tl.float32)
            acc += gy_val * w_val

        tl.store(gu_ptr + base_u + s, acc, mask=m_s)

    @triton.jit
    def _masked_dw_conv1d_bwd_wb_kernel(
        gy_ptr,
        u_ptr,
        doc_ptr,
        gw_ptr,
        gb_ptr,
        B: tl.constexpr,
        D: tl.constexpr,
        T: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        d = tl.program_id(0)
        k_offs = tl.arange(0, K_PAD)
        m_k = k_offs < K

        acc_w = tl.zeros((K_PAD,), dtype=tl.float32)
        acc_b = 0.0
        for b in range(B):
            base_u = (b * D + d) * T
            base_doc = b * T
            for t0 in range(0, T, BLOCK_T):
                t = t0 + tl.arange(0, BLOCK_T)
                m_t = t < T
                gy = tl.load(gy_ptr + base_u + t, mask=m_t, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    acc_b += tl.sum(gy, axis=0)
                doc_t = tl.load(doc_ptr + base_doc + t, mask=m_t, other=-1)

                src_t = t[:, None] - k_offs[None, :]
                m_src = m_t[:, None] & (src_t >= 0) & m_k[None, :]
                doc_src = tl.load(doc_ptr + base_doc + src_t, mask=m_src, other=-2)
                valid = m_src & (doc_t[:, None] == doc_src)
                u_val = tl.load(u_ptr + base_u + src_t, mask=valid, other=0.0).to(tl.float32)
                acc_w += tl.sum(gy[:, None] * u_val, axis=0)

        tl.store(gw_ptr + d * K + (K - 1 - k_offs), acc_w, mask=m_k)
        if HAS_BIAS:
            tl.store(gb_ptr + d, acc_b)


def _pytorch_masked_depthwise_conv1d(
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    """Speicher-effizienter PyTorch-Fallback (kein 7x unfold-Tensor)."""
    B, D, T = u.shape
    K = weight.shape[-1]
    w = weight.squeeze(1).to(u.dtype)
    if bias is not None:
        y = bias.to(u.dtype).view(1, D, 1).expand(B, D, T)
    else:
        y = torch.zeros_like(u)
    for k in range(K):
        w_k = w[:, K - 1 - k].view(1, D, 1)
        if k == 0:
            y = y + u * w_k
        else:
            same_doc = (doc_ids[:, k:] == doc_ids[:, :-k]).unsqueeze(1).to(u.dtype)
            shifted = F.pad(u[:, :, :-k] * same_doc * w_k, (k, 0))
            y = y + shifted
    return y


@torch.library.custom_op("minotaur::masked_dw_conv1d_fwd", mutates_args=())
def _masked_dw_conv1d_fwd_op(
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    if not (_HAS_TRITON and u.is_cuda):
        return _pytorch_masked_depthwise_conv1d(u, weight, bias, doc_ids)
    u_c = u.contiguous()
    w_c = weight.squeeze(1).contiguous()
    b_c = bias.contiguous() if bias is not None else None
    doc_c = doc_ids.contiguous()
    B, D, T = u_c.shape
    K = w_c.shape[1]
    y = torch.empty_like(u_c)
    BLOCK_T = 128
    _masked_dw_conv1d_fwd_kernel[(B * D, triton.cdiv(T, BLOCK_T))](
        u_c,
        w_c,
        b_c if b_c is not None else u_c,
        doc_c,
        y,
        D=D,
        T=T,
        K=K,
        HAS_BIAS=(b_c is not None),
        BLOCK_T=BLOCK_T,
    )
    return y


@_masked_dw_conv1d_fwd_op.register_fake
def _masked_dw_conv1d_fwd_fake(
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(u.shape, device=u.device, dtype=u.dtype)


@torch.library.custom_op("minotaur::masked_dw_conv1d_bwd", mutates_args=())
def _masked_dw_conv1d_bwd_op(
    grad_y: torch.Tensor,
    u: torch.Tensor,
    weight: torch.Tensor,
    doc_ids: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_c = u.contiguous()
    w_c = weight.squeeze(1).contiguous()
    doc_c = doc_ids.contiguous()
    gy_c = grad_y.contiguous()
    B, D, T = u_c.shape
    K = w_c.shape[1]

    grad_u = torch.empty_like(u_c)
    BLOCK_T = 128
    _masked_dw_conv1d_bwd_u_kernel[(B * D, triton.cdiv(T, BLOCK_T))](
        gy_c,
        w_c,
        doc_c,
        grad_u,
        D=D,
        T=T,
        K=K,
        BLOCK_T=BLOCK_T,
    )

    grad_w = torch.empty((D, K), device=u_c.device, dtype=torch.float32)
    grad_b = torch.empty((D,), device=u_c.device, dtype=torch.float32) if has_bias else torch.empty((0,), device=u_c.device, dtype=torch.float32)
    _masked_dw_conv1d_bwd_wb_kernel[(D,)](
        gy_c,
        u_c,
        doc_c,
        grad_w,
        grad_b,
        B=B,
        D=D,
        T=T,
        K=K,
        K_PAD=triton.next_power_of_2(K),
        HAS_BIAS=has_bias,
        BLOCK_T=256,
    )
    return grad_u, grad_w.unsqueeze(1).to(weight.dtype), grad_b.to(u.dtype)


@_masked_dw_conv1d_bwd_op.register_fake
def _masked_dw_conv1d_bwd_fake(
    grad_y: torch.Tensor,
    u: torch.Tensor,
    weight: torch.Tensor,
    doc_ids: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[1]
    grad_b = torch.empty((D if has_bias else 0,), device=u.device, dtype=u.dtype)
    return torch.empty(u.shape, device=u.device, dtype=u.dtype), torch.empty(weight.shape, device=weight.device, dtype=weight.dtype), grad_b


def _setup_context(ctx, inputs, output):
    u, weight, bias, doc_ids = inputs
    ctx.save_for_backward(u, weight, doc_ids)
    ctx.has_bias = bias is not None
    ctx.bias_dtype = bias.dtype if bias is not None else u.dtype


def _backward(ctx, grad_y: torch.Tensor):
    u, weight, doc_ids = ctx.saved_tensors
    grad_u, grad_w, grad_b = _masked_dw_conv1d_bwd_op(grad_y, u, weight, doc_ids, ctx.has_bias)
    return grad_u, grad_w, (grad_b.to(ctx.bias_dtype) if ctx.has_bias else None), None


_masked_dw_conv1d_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def masked_depthwise_conv1d(
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    """EoS-maskierte kausale Depthwise-Conv1d als torch.compile-fähiger custom_op (kein Graph-Break)."""
    if _HAS_TRITON and u.is_cuda:
        return _masked_dw_conv1d_fwd_op(u.contiguous(), weight.contiguous(), bias.contiguous() if bias is not None else None, doc_ids.contiguous())
    return _pytorch_masked_depthwise_conv1d(u, weight, bias, doc_ids)
