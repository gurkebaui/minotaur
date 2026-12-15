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
from config import ModelConfig, LeJEPAConfig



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
'''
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
        '''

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


        



class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization (Epps-Pulley-Test auf 1D-Slices)."""

    def __init__(self, num_slices: int = 256, t_max: float = 3.0, num_knots: int = 17):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, num_knots)
        phi = torch.exp(-0.5 * t.pow(2))
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, T, D) -> (N, D)
        z_flat = z.reshape(-1, z.shape[-1])
        N, D = z_flat.shape

        # Zufällige Einheitsvektoren für 1D-Projektionen (D, S)
        proj = torch.randn(D, self.num_slices, device=z.device, dtype=z.dtype)
        proj = F.normalize(proj, dim=0)

        # (N, S) -> (N, S, K) mit K = num_knots
        x = z_flat @ proj
        angles = x.unsqueeze(-1) * self.t

        # Empirische charakteristische Funktion vs. N(0, 1)
        ecf_real = angles.cos().mean(dim=0)
        ecf_imag = angles.sin().mean(dim=0)
        err = (ecf_real - self.phi).pow(2) + ecf_imag.pow(2)

        # Mit Gauß-Fenster über t integrieren (symmetrischer Faktor 2 für [0, t_max])
        weighted = 2.0 * err * self.phi
        ep_stat = N * torch.trapz(weighted, self.t, dim=-1)
        return ep_stat.mean()


class LeJEPA(nn.Module):
    """1-Step Latent Predictor + SIGReg ohne EMA/Stop-Gradient-Heuristiken."""

    def __init__(self, d_model: int, hidden_dim: int | None = None, lambd: float = 0.05, num_slices: int = 256):
        super().__init__()
        hidden_dim = hidden_dim or (4 * d_model)
        self.lambd = lambd
        # Entkoppelt den Loss-Raum (N(0, I)) vom Residual-Stream / Weight-Tying
        self.projector = nn.Linear(d_model, d_model)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model, bias=False),
        )
        self.sigreg = SIGReg(num_slices=num_slices)
        self.last_pred_loss = 0.0
        self.last_sigreg_loss = 0.0

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if z.shape[1] < 2:
            self.last_pred_loss = 0.0
            self.last_sigreg_loss = 0.0
            return z, z.new_zeros(())

        # Kausale 1-Step-Vorhersage im projektierten Latent Space: u_t -> u_{t+1}
        u = self.projector(z)
        pred = self.predictor(u[:, :-1, :])
        target = u[:, 1:, :]

        pred_loss = F.mse_loss(pred, target)
        sigreg_loss = self.sigreg(u)
        self.last_pred_loss = pred_loss.item()
        self.last_sigreg_loss = sigreg_loss.item()
        jepa_loss = (1.0 - self.lambd) * pred_loss + self.lambd * sigreg_loss
        return z, jepa_loss


class JEPA_block(nn.Module):
    """CSA-Block gefolgt von LeJEPA (Embedding -> CSA -> LeJEPA -> restliche Blöcke)."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg)
        self.attn = CSA(cfg)
        self.jepa = LeJEPA(
            d_model=cfg.d_model,
            hidden_dim=getattr(cfg, "jepa_predictor_hidden_dim", None),
            lambd=getattr(cfg, "jepa_lambd", 0.05),
            num_slices=getattr(cfg, "jepa_num_slices", 256),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x))
        x, jepa_loss = self.jepa(x)
        return x, jepa_loss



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

        self.jepa_block = JEPA_block(cfg)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        #self.convB = ConvBlock(cfg)
        self.ln_f = RMSNorm(cfg)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.lm_head.weight = self.tok_emb.weight

    def forward(self, x):
        B, T = x.shape

        pos = torch.arange(0, T, device=x.device)

        h = self.tok_emb(x) 
        h, jepa_loss = self.jepa_block(h)
        
        for block in self.blocks:
            h = block(h)

        #h = self.convB(h)  
        h = self.ln_f(h)

        logits = self.lm_head(h)
        return logits, jepa_loss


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
    

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = LeJEPAConfig()
    t = Transformer(cfg).to(device)
    
    x = torch.randint(0,128, (4, 16), device=device)
    y = t(x)
    
    print("Input shape: ", x.shape)
    print("output shape: ", y.shape)
