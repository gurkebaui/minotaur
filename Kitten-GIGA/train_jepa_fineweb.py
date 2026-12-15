import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if not sys.path or sys.path[0] != _ROOT:
    sys.path.insert(0, _ROOT)

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import math
import statistics
import time
from datetime import datetime

import torch
import torch.nn as nn

from config import FineWebLeJEPAConfig
from fineweb_common import (
    ComparisonDashboard,
    FineWebMemmapBatcher,
    build_optimizers,
    get_lr_scale,
)
from jepa import Transformer


class FineWebJEPATrainer:
    def __init__(self, cfg: FineWebLeJEPAConfig, reset_dashboard: bool = False):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

        cache_dir = Path(_ROOT) / cfg.cache_dir
        self.train_batcher = FineWebMemmapBatcher(
            cache_dir / "train.bin",
            seq_len=cfg.seq_len,
            batch_size=cfg.batch_size,
            max_tokens=cfg.train_tokens,
            seed=cfg.seed,
            shuffle=True,
        )
        self.val_batcher = FineWebMemmapBatcher(
            cache_dir / "val.bin",
            seq_len=cfg.seq_len,
            batch_size=cfg.batch_size,
            max_tokens=cfg.val_tokens,
            seed=cfg.seed,
            shuffle=False,
        )

        self.raw_model = Transformer(cfg).to(self.device)
        self.exec_model = (
            torch.compile(self.raw_model, mode="default", fullgraph=False)
            if (cfg.use_compile and self.device.type == "cuda")
            else self.raw_model
        )

        self.criterion = nn.CrossEntropyLoss()
        self.muon_opt, self.adamw_opt = build_optimizers(self.raw_model, cfg)
        self.vocab_size = cfg.vocab_size
        self.total_params = sum(p.numel() for p in self.raw_model.parameters())
        self.jepa_weight = float(cfg.jepa_loss_weight)

        self.dashboard = ComparisonDashboard(Path(_ROOT) / cfg.run_dir)
        if reset_dashboard:
            self.dashboard.reset()

        os.makedirs(Path(_ROOT) / "checkpoints", exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
        self.checkpoint_path = str(Path(_ROOT) / "checkpoints" / f"{cfg.model_name}_{ts}.pth")

        grad_accum = max(1, int(self.cfg.grad_accum))
        total_steps = len(self.train_batcher) // grad_accum
        tokens_per_step = self.cfg.batch_size * grad_accum * self.cfg.seq_len
        print(
            f"[LEJEPA] FineWeb-Edu 90M auf {self.device} | {self.total_params:,} Params | "
            f"BF16={cfg.use_bf16} | compile={cfg.use_compile} | jepa_w={self.jepa_weight} | "
            f"{total_steps} Steps (bs={cfg.batch_size}x{grad_accum}, {total_steps * tokens_per_step:,} Tokens)"
        )

    @torch.no_grad()
    def evaluate(self, step: int, tokens_seen: int) -> tuple[float, float]:
        self.raw_model.eval()
        ce_losses = []
        jepa_losses = []
        n_eval = min(self.cfg.eval_batches, len(self.val_batcher))
        use_amp = self.cfg.use_bf16 and self.device.type == "cuda"
        for i in range(n_eval):
            bx, by = self.val_batcher.get_batch(i, self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, jepa_loss = self.raw_model(bx)
                ce_loss = self.criterion(logits.view(-1, self.vocab_size), by.reshape(-1))
            ce_losses.append(float(ce_loss.item()))
            jepa_losses.append(float(jepa_loss.item()))
        avg_ce = statistics.fmean(ce_losses)
        avg_jepa = statistics.fmean(jepa_losses)
        ppl = math.exp(min(20.0, avg_ce))
        self.raw_model.train()
        self.dashboard.log(
            {
                "run": "lejepa",
                "kind": "eval",
                "step": step,
                "tokens": tokens_seen,
                "val_ce": avg_ce,
                "val_jepa": avg_jepa,
                "val_ppl": ppl,
            }
        )
        print(
            f"[LEJEPA][Eval] step={step} ({tokens_seen/1e6:.2f}M tok) | "
            f"Val CE {avg_ce:.4f} | PPL {ppl:.2f} | Val JEPA {avg_jepa:.4f}"
        )
        return avg_ce, ppl

    def train(self) -> None:
        grad_accum = max(1, int(self.cfg.grad_accum))
        total_steps = len(self.train_batcher) // grad_accum
        tokens_per_step = self.cfg.batch_size * grad_accum * self.cfg.seq_len
        target_tokens = total_steps * tokens_per_step
        use_amp = self.cfg.use_bf16 and self.device.type == "cuda"
        jepa_mod = self.raw_model.jepa_block.jepa

        self.dashboard.log(
            {
                "run": "lejepa",
                "kind": "meta",
                "params": self.total_params,
                "total_steps": total_steps,
                "target_tokens": target_tokens,
            }
        )

        self.raw_model.train()
        t0 = time.perf_counter()
        win_ce, win_jepa = [], []
        tokens_seen = 0

        self.evaluate(step=0, tokens_seen=0)

        for step in range(1, total_steps + 1):
            scale = get_lr_scale(step - 1, total_steps, self.cfg.warmup_steps, self.cfg.min_lr_ratio)
            muon_lr = self.cfg.muon_lr * scale
            adamw_lr = self.cfg.adamw_lr * scale
            for pg in self.muon_opt.param_groups:
                pg["lr"] = muon_lr
            for pg in self.adamw_opt.param_groups:
                pg["lr"] = adamw_lr

            self.muon_opt.zero_grad(set_to_none=True)
            self.adamw_opt.zero_grad(set_to_none=True)

            step_ce = 0.0
            step_jepa = 0.0
            base_idx = (step - 1) * grad_accum
            for micro in range(grad_accum):
                bx, by = self.train_batcher.get_batch(base_idx + micro, self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits, jepa_loss = self.exec_model(bx)
                    ce_loss = self.criterion(logits.view(-1, self.vocab_size), by.reshape(-1))
                    loss = (ce_loss + self.jepa_weight * jepa_loss) / grad_accum
                loss.backward()
                step_ce += float(ce_loss.item()) / grad_accum
                step_jepa += float(jepa_loss.item()) / grad_accum

            if self.cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.grad_clip)
            self.muon_opt.step()
            self.adamw_opt.step()

            tokens_seen += tokens_per_step
            win_ce.append(step_ce)
            win_jepa.append(step_jepa)

            if step % self.cfg.log_every == 0 or step == total_steps:
                elapsed = max(1e-3, time.perf_counter() - t0)
                tps = tokens_seen / elapsed
                eta_s = max(0.0, (target_tokens - tokens_seen) / max(1.0, tps))
                avg_ce = statistics.fmean(win_ce)
                telem = jepa_mod.read_telemetry(with_health=True)
                avg_p1 = telem["pred1"]
                avg_copy = max(1e-8, telem["copy_base"])
                gain_pct = 100.0 * (1.0 - avg_p1 / avg_copy)

                self.dashboard.log(
                    {
                        "run": "lejepa",
                        "kind": "train",
                        "step": step,
                        "tokens": tokens_seen,
                        "train_ce": avg_ce,
                        "train_jepa": statistics.fmean(win_jepa),
                        "pred1": avg_p1,
                        "roll2": telem["roll2"],
                        "copy_base": avg_copy,
                        "gain_pct": gain_pct,
                        "sigreg": telem["sigreg"],
                        "z_std": telem["z_std"],
                        "z_rank": telem["z_rank"],
                        "wm_gate": telem["wm_gate"],
                        "ctx_gate": telem["ctx_gate"],
                        "tok_per_s": tps,
                        "elapsed_s": elapsed,
                        "eta_s": eta_s,
                        "muon_lr": muon_lr,
                        "adamw_lr": adamw_lr,
                    }
                )
                print(
                    f"[LEJEPA] step {step:4d}/{total_steps} ({tokens_seen/1e6:5.2f}M tok) | "
                    f"CE {avg_ce:.4f} | P1 {avg_p1:.3f} ({gain_pct:+.1f}%) | "
                    f"SIG {telem['sigreg']:.3f} | {tps:,.0f} tok/s | ETA {eta_s/60:.1f}m"
                )
                win_ce.clear()
                win_jepa.clear()

            if step % self.cfg.eval_every == 0 or step == total_steps:
                self.evaluate(step=step, tokens_seen=tokens_seen)

        elapsed = max(1e-3, time.perf_counter() - t0)
        torch.save(self.raw_model.state_dict(), self.checkpoint_path)
        self.dashboard.log(
            {
                "run": "lejepa",
                "kind": "done",
                "steps": total_steps,
                "tokens": tokens_seen,
                "elapsed_s": elapsed,
                "avg_tok_per_s": tokens_seen / elapsed,
                "checkpoint": self.checkpoint_path,
            }
        )
        print(f"[LEJEPA] Fertig in {elapsed/60:.2f}m -> {self.checkpoint_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Optimiertes FineWeb-Edu 90M Training für LeJEPA-Transformer")
    p.add_argument("--train-tokens", type=int, default=90_000_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--reset-dashboard", action="store_true")
    args = p.parse_args()

    cfg = FineWebLeJEPAConfig(
        train_tokens=args.train_tokens,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        use_compile=not args.no_compile,
    )
    trainer = FineWebJEPATrainer(cfg, reset_dashboard=args.reset_dashboard)
    trainer.train()
