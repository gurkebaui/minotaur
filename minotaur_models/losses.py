from __future__ import annotations

import torch
import torch.nn.functional as F


class _ChunkedCutCrossEntropyFn(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, _ = hidden.shape
        per_tok_loss = torch.empty(n_tok, device=hidden.device, dtype=torch.float32)

        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                logits_c = F.linear(hidden[start:end], weight.to(hidden.dtype)).float()
                per_tok_loss[start:end] = F.cross_entropy(logits_c, targets[start:end], reduction="none")

        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_size = chunk_size
        return per_tok_loss.mean(), per_tok_loss

    @staticmethod
    def backward(ctx, grad_mean: torch.Tensor, grad_per_tok: torch.Tensor | None):
        hidden, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        n_tok = hidden.shape[0]
        base_scale = grad_mean / float(max(1, n_tok))

        grad_hidden = torch.zeros_like(hidden)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            h_c = hidden[start:end]
            t_c = targets[start:end]
            logits_c = F.linear(h_c, weight.to(h_c.dtype)).float()
            probs = F.softmax(logits_c, dim=-1)
            del logits_c
            probs[torch.arange(t_c.numel(), device=probs.device), t_c] -= 1.0
            if grad_per_tok is not None:
                scale_c = base_scale + grad_per_tok[start:end].unsqueeze(1)
                probs.mul_(scale_c)
            else:
                probs.mul_(base_scale)

            grad_hidden[start:end] = (probs.to(weight.dtype) @ weight).to(hidden.dtype)
            grad_weight.addmm_(probs.t(), h_c.float())

        return grad_hidden, grad_weight.to(weight.dtype), None, None


class _ChunkedTopKDistillFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_flat: torch.Tensor,
        lm_head_weight: torch.Tensor,
        d_ids: torch.Tensor,
        d_lps: torch.Tensor,
        chunk_size: int,
        distill_temp: float,
    ) -> torch.Tensor:
        n_tok = h_flat.shape[0]
        kl_sum = torch.zeros((), device=h_flat.device, dtype=torch.float32)

        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                h_c = h_flat[start:end]
                ids_c = d_ids[start:end]
                t_probs_c = torch.softmax(d_lps[start:end].float() / distill_temp, dim=-1)
                w_sub = lm_head_weight[ids_c]
                s_logits_k = torch.bmm(h_c.unsqueeze(1).to(w_sub.dtype), w_sub.transpose(1, 2)).squeeze(1).float()
                s_logprobs_k = F.log_softmax(s_logits_k / distill_temp, dim=-1)
                kl_c = F.kl_div(s_logprobs_k, t_probs_c, reduction="batchmean") * (distill_temp ** 2)
                kl_sum = kl_sum + kl_c * (float(end - start) / float(max(1, n_tok)))

        ctx.save_for_backward(h_flat, lm_head_weight, d_ids, d_lps)
        ctx.chunk_size = chunk_size
        ctx.distill_temp = distill_temp
        return kl_sum

    @staticmethod
    def backward(ctx, grad_kl: torch.Tensor):
        h_flat, lm_head_weight, d_ids, d_lps = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        temp = ctx.distill_temp
        n_tok, D = h_flat.shape
        scale = grad_kl.float() * (temp / float(max(1, n_tok)))

        grad_hidden = torch.zeros_like(h_flat)
        grad_weight = torch.zeros_like(lm_head_weight, dtype=torch.float32)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            h_c = h_flat[start:end]
            ids_c = d_ids[start:end]
            t_probs_c = torch.softmax(d_lps[start:end].float() / temp, dim=-1)
            w_sub = lm_head_weight[ids_c]  # (C, K, D)
            s_logits_k = torch.bmm(h_c.unsqueeze(1).to(w_sub.dtype), w_sub.transpose(1, 2)).squeeze(1).float()
            s_probs_k = torch.softmax(s_logits_k / temp, dim=-1)
            d_logits = (s_probs_k - t_probs_c) * scale  # (C, K)

            grad_hidden[start:end] = torch.bmm(d_logits.unsqueeze(1).to(w_sub.dtype), w_sub).squeeze(1).to(h_flat.dtype)
            grad_w_sub = d_logits.unsqueeze(-1) * h_c.float().unsqueeze(1)  # (C, K, D)
            grad_weight.index_add_(0, ids_c.reshape(-1), grad_w_sub.reshape(-1, D))

        return grad_hidden, grad_weight.to(lm_head_weight.dtype), None, None, None, None


def cut_cross_entropy_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    distill_ids: torch.Tensor | None = None,
    distill_logprobs: torch.Tensor | None = None,
    distill_alpha: float = 0.5,
    distill_temp: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked CCE mit optionaler Offline Top-K KL-Distillation für Modell A."""
    h_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    t_flat = targets.reshape(-1)
    ce_loss, per_tok = _ChunkedCutCrossEntropyFn.apply(h_flat, lm_head_weight, t_flat, chunk_size)

    if distill_ids is None or distill_logprobs is None or distill_alpha <= 0.0:
        return ce_loss, per_tok

    d_ids = distill_ids.reshape(-1, distill_ids.shape[-1])
    d_lps = distill_logprobs.reshape(-1, distill_logprobs.shape[-1])
    kl_sum = _ChunkedTopKDistillFn.apply(h_flat, lm_head_weight, d_ids, d_lps, chunk_size, float(distill_temp))
    total_loss = (1.0 - distill_alpha) * ce_loss + distill_alpha * kl_sum
    return total_loss, per_tok
