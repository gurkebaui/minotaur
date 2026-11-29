"""Speichereffiziente Losses ohne (N x V)-Materialisierung (Chunked Cut Cross-Entropy + Top-K KL)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class _ChunkedCutCrossEntropyFn(torch.autograd.Function):
    """Berechnet Cross-Entropy + Backward chunkweise über Tokens, spart ~1.5-24 GB VRAM."""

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
    def backward(ctx, grad_mean: torch.Tensor, grad_per_tok: torch.Tensor):
        hidden, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        n_tok = hidden.shape[0]
        scale = grad_mean / float(max(1, n_tok))

        grad_hidden = torch.zeros_like(hidden)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            h_c = hidden[start:end]
            t_c = targets[start:end]
            logits_c = F.linear(h_c, weight.to(h_c.dtype)).float()
            probs = F.softmax(logits_c, dim=-1)
            probs.scatter_add_(
                1,
                t_c.unsqueeze(1),
                torch.full((t_c.numel(), 1), -1.0, device=probs.device, dtype=probs.dtype),
            )
            probs.mul_(scale)

            grad_hidden[start:end] = (probs.to(weight.dtype) @ weight).to(hidden.dtype)
            grad_weight.addmm_(probs.t(), h_c.float())

        return grad_hidden, grad_weight.to(weight.dtype), None, None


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
    kl_sum = torch.tensor(0.0, device=h_flat.device, dtype=torch.float32)
    n_tok = h_flat.shape[0]

    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_c = h_flat[start:end]
        ids_c = d_ids[start:end]
        t_lps_c = d_lps[start:end].float()
        t_probs_c = torch.softmax(t_lps_c / distill_temp, dim=-1)

        # Gather Top-K Student Logits für dieses Chunk
        w_sub = lm_head_weight[ids_c]  # (C, K, D)
        s_logits_k = torch.bmm(h_c.unsqueeze(1).to(w_sub.dtype), w_sub.transpose(1, 2)).squeeze(1).float()
        s_logprobs_k = F.log_softmax(s_logits_k / distill_temp, dim=-1)
        kl_c = F.kl_div(s_logprobs_k, t_probs_c, reduction="batchmean") * (distill_temp ** 2)
        kl_sum = kl_sum + kl_c * (float(end - start) / float(max(1, n_tok)))

    total_loss = (1.0 - distill_alpha) * ce_loss + distill_alpha * kl_sum
    return total_loss, per_tok
