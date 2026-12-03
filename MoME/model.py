import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if not sys.path or sys.path[0] != _ROOT:
    sys.path.insert(0, _ROOT)

import torch.nn.functional as F
import torch
import torch.nn as nn
import math
from config import ModelConfig 



def precompute_rope_freqs(d_k, max_seq_len, device, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, d_k, 2, dtype=torch.float32, device=device) / d_k))
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)

    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()

def apply_rotary_emb(x, cos, sin):
    T = x.shape[-2]
    cos = cos[:T, :].unsqueeze(0).unsqueeze(1)
    sin = sin[:T, :].unsqueeze(0).unsqueeze(1)

    x_rot = torch.cat((-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]), dim=-1)
    return (x * cos) + (x_rot * sin)



class CSA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_model // cfg.n_heads 

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)

        cos, sin = precompute_rope_freqs(self.d_k, cfg.max_seq_len, device="cpu", base=cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape #Batch, Time, Dimensions

        #nfu
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1,2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1,2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1,2)


        q = apply_rotary_emb(q, self.cos.to(x.device), self.sin.to(x.device))
        k = apply_rotary_emb(k, self.cos.to(x.device), self.sin.to(x.device))


        scores = torch.matmul(q, k.transpose(-2,-1)) / math.sqrt(self.d_k) #what happens
        
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)#nsh
        scores = scores + mask

        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class ConvBlock(nn.Module):
   
    def __init__(self, cfg, kernel_size=None):
        super().__init__()
        d = cfg.d_model
        if kernel_size is None:
            kernel_size = cfg.conv_kernel_size
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        
        
        self.conv = nn.Conv1d(d, d, kernel_size, groups=d, bias=False, padding=kernel_size - 1)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        b, c, v = self.in_proj(x).chunk(3, dim=-1)   # drei Ströme
        h = b * v                                    # erstes Gate
        h = h.transpose(1, 2)                        # (B, C, T)
        h = self.conv(h)[..., :T]                    # kausale Faltung
        y = c * h.transpose(1, 2)                    # zweites Gate
        return self.out_proj(y)                      # (B, T, C)

class SwiGLU_FFN(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        hidden_dim = int(8 * d_model / 3)
        hidden_dim = ((hidden_dim + 63) // 64) * 64 #auf ein vielfaches von 64 runden

        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        gate = F.silu(self.w_gate(x))

        x_gated = gate * self.w_up(x)

        return self.w_down(x_gated)

class SwiGLU_FFNS(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        hidden_dim = int(d_model / 3)
        hidden_dim = ((hidden_dim + 63) // 64) * 64 #auf ein vielfaches von 64 runden
        #print(hidden_dim)

        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        gate = F.silu(self.w_gate(x))

        x_gated = gate * self.w_up(x)
        return self.w_down(x_gated)


class RMSNorm(nn.Module):
    def __init__(self, cfg, eps=None):
        super().__init__()
        self.eps = cfg.rms_norm_eps if eps is None else eps
        self.weight = nn.Parameter(torch.ones(cfg.d_model))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        rms = torch.rsqrt(variance + self.eps)

        return x * rms * self.weight 

class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        #self.dataset = CustomDataset()
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        #self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model) #depreciated

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(2)])
        self.conv_blocks = nn.ModuleList([ConvTransformerBlock(cfg) for _ in range(3)])
        self.moe = nn.ModuleList([MoME(cfg) for _ in range(3)])
        self.ln_f = RMSNorm(cfg)


        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.lm_head.weight = self.tok_emb.weight

    def forward(self, x):
        B, T = x.shape

        #pos = torch.arange(0, T, device=x.device)

        h = self.tok_emb(x) 
        
        for block in self.blocks:
            h = block(h)

        for block in self.conv_blocks:
            for _ in range(3):
                h = block(h)

        for block in self.moe:
            h = block(h)

        logits = self.lm_head(self.ln_f(h))
        return logits


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg)
        self.attn = CSA(cfg)
        self.ln2 = RMSNorm(cfg)
        self.ffn = SwiGLU_FFN(cfg.d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class ConvTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg)
        self.conv = ConvBlock(cfg)
        self.ln2 = RMSNorm(cfg)
        self.ffn = SwiGLU_FFNS(cfg.d_model)

    def forward(self, x):
        x = x + self.conv(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class MoME(nn.Module):

    def __init__(self, cfg, n_experts=None, top_k=None):
        super().__init__()
        self.cfg = cfg
        self.n_experts = n_experts if n_experts is not None else getattr(cfg, "n_experts", 8)
        self.top_k = min(top_k if top_k is not None else getattr(cfg, "moe_top_k", 2), self.n_experts)

        
        self.ln_attn = RMSNorm(cfg)
        self.attn = ConvBlock(cfg)

        self.ln_moe = RMSNorm(cfg)
        self.router = nn.Linear(cfg.d_model, self.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU_FFNS(cfg.d_model) for _ in range(self.n_experts)])
        self.shared_expert = SwiGLU_FFNS(cfg.d_model)

    def forward(self, x):
        
        h = x + self.attn(self.ln_attn(x)) # Conv attn

        #routing (and norm)
        norm_h = self.ln_moe(h)
        B, T, C = norm_h.shape
        flat_h = norm_h.view(-1, C)

        router_probs = torch.softmax(self.router(flat_h), dim=-1)
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        routed_out = torch.zeros_like(flat_h)
        for expert_idx, expert in enumerate(self.experts):
            token_mask, slot_idx = torch.where(topk_indices == expert_idx)
            if token_mask.numel() == 0:
                continue
            expert_out = expert(flat_h[token_mask])
            weights = topk_weights[token_mask, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_mask, expert_out * weights)

        # shared exp and residual
        moe_out = routed_out.view(B, T, C) + self.shared_expert(norm_h)
        return h + moe_out
    

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig()
    t = Transformer(cfg).to(device)
    
    x = torch.randint(0,128, (4, 16), device=device)
    y = t(x)
    
    print("Input shape: ", x.shape)
    print("output shape: ", y.shape)
