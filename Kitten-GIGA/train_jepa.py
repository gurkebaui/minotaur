import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if not sys.path or sys.path[0] != _ROOT:
    sys.path.insert(0, _ROOT)

import math
import os
import statistics
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import AdamW, Muon
from torch.utils.data import DataLoader

from config import LeJEPAConfig
from data import CustomDataset
from eval_data import EvalDataset
from jepa import Transformer


def get_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_ratio

    decay_ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_ratio + coeff * (1.0 - min_ratio)


class Trainer(nn.Module):
    def __init__(self, cfg: LeJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        self.eval_dataset = EvalDataset(cfg)
        self.dataset = CustomDataset(cfg)
        self.model = Transformer(cfg).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.vocab_size = len(self.dataset.tokenizer)

        gen = torch.Generator().manual_seed(cfg.seed)
        self.dataloader = DataLoader(
            self.dataset, batch_size=cfg.batch_size, shuffle=True, generator=gen
        )
        self.eval_dataloader = DataLoader(
            self.eval_dataset, batch_size=cfg.batch_size, shuffle=False
        )
        self.epochs = cfg.epochs

        muon_params = []
        adamw_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            is_embed_or_head = any(
                x in name
                for x in ["tok_emb", "lm_head", "wte", "wpe", "embed", "classifier", "output"]
            )
            if param.ndim == 2 and not is_embed_or_head:
                muon_params.append(param)
            else:
                adamw_params.append(param)

        self.muon_opt = Muon(muon_params, lr=cfg.muon_lr, momentum=cfg.muon_momentum)
        self.adamw_opt = AdamW(
            adamw_params, lr=cfg.adamw_lr, betas=cfg.adamw_betas, weight_decay=cfg.weight_decay
        )

        timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M")
        os.makedirs("checkpoints", exist_ok=True)
        self.checkpoint_path = f"checkpoints/{cfg.model_name}_{timestamp}.pth"

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Starte LeJEPA-Training auf {self.device} ({total_params:,} Parameter)...")
        self.model.train()

    def train(self):
        global_step = 0
        total_steps = self.epochs * len(self.dataloader)
        jepa_mod = self.model.jepa_block.jepa

        for epoch in range(self.epochs):
            tot_losses, ce_losses, jepa_losses, pred_losses, sigreg_losses = [], [], [], [], []
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                scale = get_lr_scale(global_step, total_steps, self.cfg.warmup_steps)
                muon_lr = self.cfg.muon_lr * scale
                adamw_lr = self.cfg.adamw_lr * scale
                for param_group in self.adamw_opt.param_groups:
                    param_group["lr"] = adamw_lr
                for param_group in self.muon_opt.param_groups:
                    param_group["lr"] = muon_lr

                self.muon_opt.zero_grad()
                self.adamw_opt.zero_grad()

                logits, jepa_loss = self.model(batch_x)
                ce_loss = self.criterion(logits.view(-1, self.vocab_size), batch_y.reshape(-1))
                loss = ce_loss + self.cfg.jepa_loss_weight * jepa_loss

                loss.backward()
                self.muon_opt.step()
                self.adamw_opt.step()
                global_step += 1

                tot_losses.append(loss.item())
                ce_losses.append(ce_loss.item())
                jepa_losses.append(jepa_loss.item())
                pred_losses.append(jepa_mod.last_pred_loss)
                sigreg_losses.append(jepa_mod.last_sigreg_loss)

            print(
                f"Epoch {epoch + 1:3d}/{self.epochs} | "
                f"Total {statistics.fmean(tot_losses):.4f} | "
                f"CE {statistics.fmean(ce_losses):.4f} | "
                f"JEPA {statistics.fmean(jepa_losses):.4f} "
                f"(Pred {statistics.fmean(pred_losses):.4f}, SIGReg {statistics.fmean(sigreg_losses):.4f}) | "
                f"{datetime.now().strftime('%H:%M:%S')} | "
                f"lr(muon={muon_lr:.2e}, adamw={adamw_lr:.2e})"
            )

        print(
            f"\nFinished Training! at {datetime.now().strftime('%Y-%m-%d_%H:%M:%S')} "
            f"in {global_step} Steps"
        )
        print("saving...")
        torch.save(self.model.state_dict(), self.checkpoint_path)
        print(f"saved at {self.checkpoint_path}")

    def eval(self):
        self.model.eval()
        ce_losses, jepa_losses, pred_losses, sigreg_losses = [], [], [], []
        jepa_mod = self.model.jepa_block.jepa
        print("evaluation")
        with torch.no_grad():
            for batch_x, batch_y in self.eval_dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                logits, jepa_loss = self.model(batch_x)
                ce_loss = self.criterion(logits.view(-1, self.vocab_size), batch_y.reshape(-1))
                ce_losses.append(ce_loss.item())
                jepa_losses.append(jepa_loss.item())
                pred_losses.append(jepa_mod.last_pred_loss)
                sigreg_losses.append(jepa_mod.last_sigreg_loss)

        avg_ce = statistics.fmean(ce_losses)
        avg_jepa = statistics.fmean(jepa_losses)
        avg_pred = statistics.fmean(pred_losses)
        avg_sigreg = statistics.fmean(sigreg_losses)
        ppl = torch.exp(torch.tensor(avg_ce)).item()
        print(f"Avg CE Loss: {avg_ce:.4f}")
        print(f"Avg JEPA Loss: {avg_jepa:.4f} (Pred: {avg_pred:.4f}, SIGReg: {avg_sigreg:.4f})")
        print(f"PPL: {ppl:.2f}")


if __name__ == "__main__":
    cfg = LeJEPAConfig()
    t = Trainer(cfg)
    t.train()
    t.eval()
