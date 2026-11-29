"""Produktions-Trainer für Modell A (External Allowed) & Modell B (100% From Scratch)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from minotaur_models.configs import ModelAConfig, ModelBConfig
from minotaur_models.data import (
    GPT2TokenizerWrapper,
    OfflineTopKDistillCache,
    PackedDataset,
    prepare_or_load_corpus,
)
from minotaur_models.model_a import MinotaurModelA
from minotaur_models.model_b import MinotaurModelB
from minotaur_models.optim import ModelEMA, WSDScheduler, build_optimizer


def _make_run_dir(root: Path, model_tag: str, scale: str, user_tag: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = f"{ts}_{model_tag}_{scale}" + (f"_{user_tag}" if user_tag else "")
    d = root / name
    d.mkdir(parents=True, exist_ok=False)
    return d


@torch.no_grad()
def _evaluate(model, val_ds: PackedDataset, bytes_per_token: float, seq_len: int, batch_size: int, device: torch.device, max_batches: int = 32) -> tuple[float, float]:
    model.eval()
    rng = random.Random(2026)
    losses = []
    for _ in range(max_batches):
        x, y, d, _ = val_ds.sample_batch(batch_size, seq_len, rng, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model(x, doc_ids=d)
            loss, _ = model.compute_loss(h, y)
        losses.append(float(loss.item()))
    model.train()
    mean_loss = sum(losses) / max(1, len(losses))
    return mean_loss, mean_loss / (max(1e-6, bytes_per_token) * math.log(2.0))


def main() -> int:
    p = argparse.ArgumentParser(description="Minotaur Modell A / Modell B Trainer")
    p.add_argument("--model", choices=["a", "b"], required=True, help="a = Modell A (External Allowed), b = Modell B (100%% From Scratch)")
    p.add_argument("--scale", choices=["test_small", "mid_500m", "target_3b"], default="test_small")
    p.add_argument("--hardware", choices=["rtx4060ti", "h100"], default="rtx4060ti")
    p.add_argument("--dataset", choices=["fineweb_edu", "tinystories", "synthetic"], default="fineweb_edu")
    p.add_argument("--cache-dir", type=str, default="minotaur_exp/cache")
    p.add_argument("--runs-dir", type=str, default="minotaur_models/runs")
    p.add_argument("--max-minutes", type=float, default=60.0)
    p.add_argument("--max-steps", type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--warm-start", type=str, default=None, help="Nur Modell A: Pfad zu Minotaur-Checkpoint")
    p.add_argument("--warm-start-hf", type=str, default=None, help="Nur Modell A: HuggingFace Modellname")
    p.add_argument("--distill-teacher", type=str, default=None, help="Nur Modell A: Teacher-Modell für Offline Top-16 Distill")
    p.add_argument("--no-self-growth", action="store_true", help="Nur Modell B: Stage-1-Wachstum überspringen")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()

    if args.model == "a":
        cfg = ModelAConfig()
        cfg.apply_scale(args.scale)
        cfg.apply_hardware(args.hardware)
        cfg.warm_start_path = args.warm_start
        cfg.warm_start_hf = args.warm_start_hf
        if args.distill_teacher:
            cfg.use_offline_distill = True
            cfg.teacher_model_name = args.distill_teacher
    else:
        if args.warm_start or args.warm_start_hf or args.distill_teacher:
            raise ValueError("Modell B ist strikt 100% From Scratch — keine externen Checkpoints oder Teacher erlaubt!")
        cfg = ModelBConfig()
        cfg.apply_scale(args.scale)
        cfg.apply_hardware(args.hardware)
        if args.no_self_growth:
            cfg.use_self_growth = False

    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
        cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.max_minutes = args.max_minutes
    cfg.max_steps = args.max_steps
    cfg.eval_every_steps = args.eval_every
    cfg.save_every_steps = args.save_every

    run_dir = _make_run_dir(Path(args.runs_dir), f"model{args.model}", args.scale, args.tag)
    log_path = run_dir / "train.log"

    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = GPT2TokenizerWrapper()
    meta = prepare_or_load_corpus(args.dataset, tok, Path(args.cache_dir), logger=log)
    train_ds = PackedDataset(meta["train_bin"], cfg.seq_len, meta["eos_id"])
    val_ds = PackedDataset(meta["val_bin"], cfg.seq_len, meta["eos_id"])

    distill_cache = None
    if isinstance(cfg, ModelAConfig) and cfg.use_offline_distill and cfg.teacher_model_name:
        distill_cache = OfflineTopKDistillCache(
            cfg.teacher_model_name, train_ds, Path(args.cache_dir), top_k=cfg.distill_top_k, device=str(device), logger=log
        )

    # Modell-Initialisierung
    is_growth = isinstance(cfg, ModelBConfig) and cfg.use_self_growth
    if isinstance(cfg, ModelAConfig):
        raw_model = MinotaurModelA(cfg)
        if cfg.warm_start_path:
            ws = raw_model.warm_start_from_checkpoint(cfg.warm_start_path, mode=cfg.warm_start_mode)
            log(f"[ModelA] Warm-Start aus '{cfg.warm_start_path}': {ws}")
        elif cfg.warm_start_hf:
            ws = raw_model.warm_start_from_hf(cfg.warm_start_hf)
            log(f"[ModelA] HF Warm-Start: {ws}")
        active_cfg = cfg
    else:
        if is_growth:
            raw_model, active_cfg = MinotaurModelB.build_stage1(cfg)
            log(f"[ModelB] Stage-1 From-Scratch Init: d_model={active_cfg.d_model}, n_layers={active_cfg.n_layers}")
        else:
            raw_model = MinotaurModelB(cfg)
            active_cfg = cfg

    raw_model = raw_model.to(device=device, dtype=torch.bfloat16)
    p_sum = raw_model.parameter_summary()
    log(f"[Init] Params: total={p_sum['total']/1e6:.2f}M (backbone={p_sum['backbone']/1e6:.2f}M, ultramem={p_sum['ultramem']/1e6:.2f}M)")

    exec_model = torch.compile(raw_model, mode=cfg.hardware.compile_mode, fullgraph=False) if (cfg.hardware.use_compile and device.type == "cuda") else raw_model
    optimizer, lomo = build_optimizer(raw_model, active_cfg)
    ema = ModelEMA(raw_model, decay=cfg.ema_decay, update_every=cfg.ema_update_every) if cfg.use_ema else None
    wsd = WSDScheduler(cfg.max_steps, cfg.wsd_warmup_frac, cfg.wsd_decay_frac, enabled=cfg.use_wsd)

    rng = random.Random(cfg.seed)
    metrics_path = run_dir / "metrics.jsonl"
    budget_sec = cfg.max_minutes * 60.0
    t_start = time.perf_counter()
    step = 0
    grew = False

    exec_model.train()
    while step < cfg.max_steps and (time.perf_counter() - t_start) < budget_sec:
        progress = max(step / max(1, cfg.max_steps), (time.perf_counter() - t_start) / max(1e-3, budget_sec))

        if is_growth and (not grew) and progress >= cfg.growth_split_frac:
            grew = True
            _, pre_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=8)
            if lomo is not None:
                lomo.remove()
            del optimizer, exec_model
            raw_model = raw_model.grow_to_target(cfg).to(device=device, dtype=torch.bfloat16)
            exec_model = torch.compile(raw_model, mode=cfg.hardware.compile_mode, fullgraph=False) if (cfg.hardware.use_compile and device.type == "cuda") else raw_model
            optimizer, lomo = build_optimizer(raw_model, cfg)
            ema = ModelEMA(raw_model, decay=cfg.ema_decay, update_every=cfg.ema_update_every) if cfg.use_ema else None
            active_cfg = cfg
            _, post_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=8)
            p_sum2 = raw_model.parameter_summary()
            log(f"[ModelB] Self-Growth ausgeführt -> {p_sum2['total']/1e6:.2f}M Params | BPB: {pre_bpb:.4f} -> {post_bpb:.4f}")

        cur_seq = active_cfg.seq_len
        if isinstance(cfg, ModelBConfig) and cfg.seq_len_warmup and progress < 0.20:
            cur_seq = min(active_cfg.seq_len, max(256, active_cfg.seq_len // 2))

        lr_scale = wsd.get_lr_scale_by_progress(progress)
        if lomo is not None:
            lomo.begin_step(lr_scale)
        else:
            optimizer.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        loss_val = 0.0
        for _ in range(active_cfg.grad_accum_steps):
            x, y, d, b_idx = train_ds.sample_batch(active_cfg.batch_size, cur_seq, rng, device)
            d_ids, d_lps = distill_cache.get_batch(b_idx, cur_seq, device) if distill_cache is not None else (None, None)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h = exec_model(x, doc_ids=d if active_cfg.use_doc_masking else None)
                if isinstance(raw_model, MinotaurModelA):
                    loss, _ = raw_model.compute_loss(h, y, distill_ids=d_ids, distill_logprobs=d_lps)
                else:
                    loss, _ = raw_model.compute_loss(h, y)
            (loss / float(active_cfg.grad_accum_steps)).backward()
            loss_val += float(loss.detach().item()) / float(active_cfg.grad_accum_steps)

        if lomo is not None:
            grad_norm = lomo.end_step()
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), active_cfg.grad_clip))
            optimizer.step(lr_scale=lr_scale)

        if ema is not None:
            ema.update(raw_model)

        dt = max(1e-6, time.perf_counter() - t0)
        tps = (active_cfg.batch_size * active_cfg.grad_accum_steps * cur_seq) / dt
        if step % active_cfg.log_every_steps == 0:
            rec = {"step": step, "loss": round(loss_val, 4), "lr_scale": round(lr_scale, 4), "tps": round(tps, 1), "grad_norm": round(grad_norm, 3), "seq_len": cur_seq}
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            log(f"step={step:>5} loss={loss_val:.4f} tps={tps:>8.1f} gn={grad_norm:.2f}")

        if step > 0 and step % active_cfg.eval_every_steps == 0:
            vl, vb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=16)
            log(f"[Eval] step={step} val_loss={vl:.4f} val_bpb={vb:.4f}")

        if step > 0 and step % active_cfg.save_every_steps == 0:
            torch.save({"config": active_cfg.to_dict(), "model_state": raw_model.state_dict(), "step": step}, run_dir / "checkpoint_latest.pt")

        step += 1

    # Finale Validation (mit EMA) & Checkpoint
    if ema is not None:
        ema.apply_to(raw_model)
    val_loss, val_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=32)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    torch.save({"config": active_cfg.to_dict(), "model_state": raw_model.state_dict(), "step": step, "val_bpb": val_bpb}, run_dir / "checkpoint_final.pt")

    prompt_ids = torch.tensor([tok.encode("The future of artificial intelligence")], dtype=torch.long, device=device)
    gen_ids = raw_model.generate(prompt_ids, max_new_tokens=32)
    log(f"[Fertig] steps={step} val_loss={val_loss:.4f} val_bpb={val_bpb:.4f} peak_vram={peak_mb:.1f} MB")
    log(f"[Sample] {tok.decode(gen_ids[0].tolist())!r}")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
