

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

from minotaur_models.configs import ModelAConfig, ModelBConfig, Run2Config
from minotaur_models.data import (
    HFTokenizerWrapper,
    OfflineTopKDistillCache,
    PackedDataset,
    prepare_or_load_corpus,
)
from minotaur_models.model_a import MinotaurModelA
from minotaur_models.model_b import MinotaurModelB
from minotaur_models.run2 import MinotaurRun2
from minotaur_models.optim import (
    ModelEMA,
    WSDScheduler,
    build_optimizer,
    clip_grad_norm_with_sparse,
)


def _make_run_dir(root: Path, model_tag: str, scale: str, user_tag: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = f"{ts}_{model_tag}_{scale}" + (f"_{user_tag}" if user_tag else "")
    d = root / name
    d.mkdir(parents=True, exist_ok=False)
    return d


@torch.no_grad()
def _evaluate(
    model,
    val_ds: PackedDataset,
    bytes_per_token: float,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 32,
    num_loops: int | None = None,
) -> tuple[float, float]:
    model.eval()
    rng = random.Random(2026)
    losses = []
    for _ in range(max_batches):
        x, y, d, _ = val_ds.sample_batch(batch_size, seq_len, rng, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model(x, doc_ids=d, num_loops=num_loops) if isinstance(model, MinotaurRun2) else model(x, doc_ids=d)
            loss, _ = model.compute_loss(h, y)
        losses.append(float(loss.item()))
    model.train()
    mean_loss = sum(losses) / max(1, len(losses))
    return mean_loss, mean_loss / (max(1e-6, bytes_per_token) * math.log(2.0))


def main() -> int: # holy flagging, why do ai models love this so much? i like my configs more tbh
    p = argparse.ArgumentParser(description="Minotaur Modell A / Modell B / Run 2 Trainer")
    p.add_argument("--model", choices=["a", "b", "run2"], required=True, help="a = Modell A, b = Modell B (100%% From Scratch), run2 = Looped Reasoning")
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
    p.add_argument("--distill-max-chunks", type=int, default=1024, help="Nur Modell A: Anzahl gecachter Teacher-Chunks")
    p.add_argument("--distill-mix-prob", type=float, default=0.5, help="Nur Modell A: Anteil Distill-Batches (0..1)")
    p.add_argument("--distill-batch-size", type=int, default=4, help="Nur Modell A: Batch-Size beim Offline-Preprocess")
    p.add_argument("--distill-no-4bit", action="store_true", help="Nur Modell A: Teacher in BF16 statt 4-Bit laden")
    p.add_argument("--distill-only-cached", action="store_true", help="Nur Modell A: Ausschließlich auf gecachten Distill-Chunks trainieren")
    p.add_argument("--tokenizer", type=str, default=None, help="HF Tokenizer-Name (Default: gpt2, bzw. Teacher bei Modell A)")
    p.add_argument("--schedule-by", choices=["auto", "steps", "time"], default="auto", help="WSD/Growth Progress-Basis")
    p.add_argument("--no-self-growth", action="store_true", help="Nur Modell B: Stage-1-Wachstum überspringen")
    p.add_argument("--upcycle-from", type=str, default=None, help="Nur Run 2: Pfad zu Run-1-Checkpoint für Loop-Upcycling")
    p.add_argument("--min-loops", type=int, default=1, help="Nur Run 2: Minimale Loop-Tiefe R")
    p.add_argument("--max-loops", type=int, default=4, help="Nur Run 2: Maximale Loop-Tiefe R")
    p.add_argument("--tbptt-k", type=int, default=1, help="Nur Run 2: Truncated-BPTT-Tiefe k")
    p.add_argument("--mor-capacity", type=float, default=0.35, help="Nur Run 2: MoR aktive Token-Quote ab Loop 2")
    p.add_argument("--no-mor", action="store_true", help="Nur Run 2: Mixture-of-Recursions deaktivieren")
    p.add_argument("--no-yoco-conv", action="store_true", help="Nur Run 2: Modul E4 YOCO-Conv deaktivieren")
    p.add_argument("--upcycle-backbone-lr-scale", type=float, default=0.25, help="Nur Run 2: Backbone-LR-Faktor beim Upcycling")
    p.add_argument("--loop-adapter-lr-mult", type=float, default=5.0, help="Nur Run 2: LR-Multiplikator für Loop-Adapter")
    p.add_argument("--train-tokens", type=int, default=50_000_000, help="Ziel-Tokens für Trainings-Cache (z. B. 500000000)")
    p.add_argument("--val-tokens", type=int, default=2_000_000, help="Ziel-Tokens für Val-Cache")
    p.add_argument("--prepare-data-only", action="store_true", help="Nur Korpus-Cache laden/bauen und sauber beenden")
    p.add_argument("--resume", type=str, default=None, help="Pfad zu checkpoint_latest.pt zum Fortsetzen")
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
        cfg.distill_max_chunks = max(1, int(args.distill_max_chunks))
        cfg.distill_mix_prob = max(0.0, min(1.0, float(args.distill_mix_prob)))
        cfg.distill_batch_size = max(1, int(args.distill_batch_size))
        cfg.distill_load_in_4bit = not args.distill_no_4bit
        cfg.tokenizer_name = args.tokenizer or args.distill_teacher or "gpt2"
    elif args.model == "b":
        if args.warm_start or args.warm_start_hf or args.distill_teacher:
            raise ValueError("Modell B ist strikt 100% From Scratch — keine externen Checkpoints oder Teacher erlaubt!")
        cfg = ModelBConfig()
        cfg.apply_scale(args.scale)
        cfg.apply_hardware(args.hardware)
        cfg.tokenizer_name = args.tokenizer or "gpt2"
        if args.no_self_growth:
            cfg.use_self_growth = False
    else:
        cfg = Run2Config()
        cfg.apply_scale(args.scale)
        cfg.apply_hardware(args.hardware)
        cfg.upcycle_from = args.upcycle_from
        cfg.min_loops = max(1, int(args.min_loops))
        cfg.max_loops = max(cfg.min_loops, int(args.max_loops))
        cfg.tbptt_k = max(1, int(args.tbptt_k))
        cfg.mor_capacity = max(0.05, min(1.0, float(args.mor_capacity)))
        cfg.use_mor = not args.no_mor
        cfg.use_yoco_conv_core = not args.no_yoco_conv
        cfg.upcycle_backbone_lr_scale = max(0.01, float(args.upcycle_backbone_lr_scale))
        cfg.loop_adapter_lr_mult = max(0.1, float(args.loop_adapter_lr_mult))
        if cfg.upcycle_from:
            up_meta = torch.load(cfg.upcycle_from, map_location="cpu", weights_only=False).get("config", {})
            for fld in (
                "tokenizer_name",
                "vocab_size",
                "d_model",
                "n_layers",
                "n_heads",
                "n_kv_heads",
                "mlp_dim",
                "cola_rank_ratio",
                "cola_rank_override",
                "mla_kv_lora_rank",
                "swa_window",
                "use_mup",
                "ultramem_layers",
                "ultramem_num_tables",
                "ultramem_keys_sqrt",
                "ultramem_val_dim",
            ):
                if fld in up_meta:
                    setattr(cfg, fld, up_meta[fld])
            if cfg.n_layers == 16:
                cfg.prelude_layers, cfg.core_layers, cfg.coda_layers = 4, 8, 4
            elif cfg.n_layers == 20:
                cfg.prelude_layers, cfg.core_layers, cfg.coda_layers = 4, 12, 4
            elif cfg.n_layers == 28:
                cfg.prelude_layers, cfg.core_layers, cfg.coda_layers = 8, 12, 8
        if args.tokenizer:
            cfg.tokenizer_name = args.tokenizer

    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
        cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.max_minutes = args.max_minutes
    cfg.max_steps = args.max_steps
    cfg.eval_every_steps = args.eval_every
    cfg.save_every_steps = args.save_every

    if args.prepare_data_only:
        tok_prep = HFTokenizerWrapper(cfg.tokenizer_name)
        meta_prep = prepare_or_load_corpus(
            args.dataset,
            tok_prep,
            Path(args.cache_dir),
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
        )
        print(f"[Data] Bereit: train={meta_prep['train_tokens']:,} Tokens, val={meta_prep['val_tokens']:,} Tokens", flush=True)
        return 0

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

    tok = HFTokenizerWrapper(cfg.tokenizer_name)
    if tok.vocab_size > cfg.vocab_size:
        cfg.vocab_size = ((tok.vocab_size + 63) // 64) * 64
    if cfg.vocab_size > 65_536:
        cfg.hardware.cce_chunk_size = min(cfg.hardware.cce_chunk_size, max(128, (1024 * 50304) // cfg.vocab_size))
        log(f"[Vocab] Großes Vokabular ({cfg.vocab_size}) -> CCE chunk_size={cfg.hardware.cce_chunk_size}")
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    meta = prepare_or_load_corpus(
        args.dataset,
        tok,
        Path(args.cache_dir),
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        logger=log,
    )
    train_ds = PackedDataset(meta["train_bin"], cfg.seq_len, meta["eos_id"])
    val_ds = PackedDataset(meta["val_bin"], cfg.seq_len, meta["eos_id"])

    distill_cache = None
    if isinstance(cfg, ModelAConfig) and cfg.use_offline_distill and cfg.teacher_model_name:
        distill_cache = OfflineTopKDistillCache(
            cfg.teacher_model_name,
            train_ds,
            Path(args.cache_dir),
            top_k=cfg.distill_top_k,
            max_chunks=cfg.distill_max_chunks,
            device=str(device),
            logger=log,
            student_tokenizer=tok,
            batch_size=cfg.distill_batch_size,
            load_in_4bit=cfg.distill_load_in_4bit,
        )

    resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    resumed_grew = bool(resume_payload.get("grew", False)) if resume_payload else False

    # Model initialization (direkt auf Target-Device + BF16 bei CUDA, vermeidet 21 GB CPU-FP32-Init bei 3B)
    is_growth = isinstance(cfg, ModelBConfig) and cfg.use_self_growth
    prev_dtype = torch.get_default_dtype()
    try:
        if device.type == "cuda":
            torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            if isinstance(cfg, ModelAConfig):
                raw_model = MinotaurModelA(cfg)
                active_cfg = cfg
            elif isinstance(cfg, Run2Config):
                raw_model = MinotaurRun2(cfg)
                active_cfg = cfg
            else:
                if is_growth and not resumed_grew:
                    raw_model, active_cfg = MinotaurModelB.build_stage1(cfg)
                    log(f"[ModelB] Stage-1 From-Scratch Init: d_model={active_cfg.d_model}, n_layers={active_cfg.n_layers}")
                else:
                    raw_model = MinotaurModelB(cfg, zero_init_ultramem=resumed_grew)
                    active_cfg = cfg
    finally:
        torch.set_default_dtype(prev_dtype)

    if resume_payload is not None:
        raw_model.load_state_dict(resume_payload["model_state"])
        log(f"[Resume] Modell-Gewichte geladen aus '{args.resume}' (step={resume_payload.get('step', 0)}, grew={resumed_grew})")
    elif isinstance(cfg, Run2Config) and cfg.upcycle_from:
        up = raw_model.upcycle_from_run1(cfg.upcycle_from)
        log(f"[Run2] Verlustfreies Loop-Upcycling aus '{cfg.upcycle_from}': {up}")
    elif isinstance(cfg, ModelAConfig):
        if cfg.warm_start_path:
            ws = raw_model.warm_start_from_checkpoint(cfg.warm_start_path, mode=cfg.warm_start_mode)
            log(f"[ModelA] Warm-Start aus '{cfg.warm_start_path}': {ws}")
        elif cfg.warm_start_hf:
            ws = raw_model.warm_start_from_hf(cfg.warm_start_hf)
            log(f"[ModelA] HF Warm-Start: {ws}")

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
    paused_sec = 0.0
    elapsed_offset = 0.0
    step = 0
    grew = resumed_grew
    saved_pre_cooldown = False
    growth_step: int | None = resume_payload.get("growth_step") if resume_payload else None

    if resume_payload is not None:
        if "optimizer_state" in resume_payload and hasattr(optimizer, "load_state_dict"):
            optimizer.load_state_dict(resume_payload["optimizer_state"])
        if ema is not None and resume_payload.get("ema_state") is not None:
            ema.load_state_dict(resume_payload["ema_state"])
        if "rng_state" in resume_payload:
            rng.setstate(resume_payload["rng_state"])
        step = int(resume_payload.get("step", 0))
        elapsed_offset = float(resume_payload.get("train_elapsed", 0.0))

    def _compute_progress(cur_step: int, train_elapsed: float) -> float:
        if args.schedule_by == "steps":
            return cur_step / max(1, cfg.max_steps)
        if args.schedule_by == "time":
            return train_elapsed / max(1e-3, budget_sec)
        return max(cur_step / max(1, cfg.max_steps), train_elapsed / max(1e-3, budget_sec))

    exec_model.train()
    while step < cfg.max_steps and (elapsed_offset + (time.perf_counter() - t_start) - paused_sec) < budget_sec:
        train_elapsed = elapsed_offset + (time.perf_counter() - t_start) - paused_sec
        progress = _compute_progress(step, train_elapsed)

        if is_growth and (not grew) and progress >= cfg.growth_split_frac:
            grew = True
            growth_step = step
            t_pause = time.perf_counter()
            _, pre_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=8)
            if lomo is not None:
                lomo.remove()
            del optimizer, exec_model
            if device.type == "cuda":
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
            raw_model = raw_model.grow_to_target(cfg).to(device=device, dtype=torch.bfloat16)
            exec_model = torch.compile(raw_model, mode=cfg.hardware.compile_mode, fullgraph=False) if (cfg.hardware.use_compile and device.type == "cuda") else raw_model
            optimizer, lomo = build_optimizer(raw_model, cfg)
            ema = ModelEMA(raw_model, decay=cfg.ema_decay, update_every=cfg.ema_update_every) if cfg.use_ema else None
            active_cfg = cfg
            _, post_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=8)
            paused_sec += time.perf_counter() - t_pause
            p_sum2 = raw_model.parameter_summary()
            log(f"[ModelB] Self-Growth ausgeführt -> {p_sum2['total']/1e6:.2f}M Params | BPB: {pre_bpb:.4f} -> {post_bpb:.4f}")

        cur_seq = active_cfg.seq_len
        if isinstance(cfg, ModelBConfig) and cfg.seq_len_warmup and progress < 0.20:
            cur_seq = min(active_cfg.seq_len, max(256, active_cfg.seq_len // 2))

        lr_scale = wsd.get_lr_scale_by_progress(progress)
        if (
            not saved_pre_cooldown
            and not isinstance(raw_model, MinotaurRun2)
            and cfg.use_wsd
            and progress >= wsd.decay_start
        ):
            saved_pre_cooldown = True
            torch.save(
                {"config": active_cfg.to_dict(), "model_state": raw_model.state_dict(), "step": step},
                run_dir / "checkpoint_pre_cooldown.pt",
            )
            log(f"[Save] Pre-Cooldown Checkpoint gespeichert bei step={step} (für optionales Run-2-Upcycling)")
        if growth_step is not None and (step - growth_step) < 200:
            lr_scale *= float(step - growth_step + 1) / 200.0
        if lomo is not None:
            lomo.begin_step(lr_scale)
        else:
            optimizer.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        loss_val = 0.0
        cur_loops = None
        if isinstance(raw_model, MinotaurRun2):
            hi_loops = min(cfg.max_loops, 2) if progress < cfg.loop_warmup_frac else cfg.max_loops
            cur_loops = rng.randint(cfg.min_loops, max(cfg.min_loops, hi_loops))

        for _ in range(active_cfg.grad_accum_steps):
            if distill_cache is not None:
                use_distill = args.distill_only_cached or (rng.random() < cfg.distill_mix_prob)
                if use_distill:
                    x, y, d, b_idx = train_ds.sample_batch(
                        active_cfg.batch_size, cur_seq, rng, device, max_chunk_idx=distill_cache.max_chunks
                    )
                    d_ids, d_lps = distill_cache.get_batch(b_idx, cur_seq, device)
                else:
                    x, y, d, _ = train_ds.sample_batch(active_cfg.batch_size, cur_seq, rng, device, max_chunk_idx=None)
                    d_ids, d_lps = None, None
            else:
                x, y, d, _ = train_ds.sample_batch(active_cfg.batch_size, cur_seq, rng, device, max_chunk_idx=None)
                d_ids, d_lps = None, None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if isinstance(raw_model, MinotaurRun2):
                    h = exec_model(x, doc_ids=d if active_cfg.use_doc_masking else None, num_loops=cur_loops, tbptt_k=cfg.tbptt_k)
                else:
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
            grad_norm = clip_grad_norm_with_sparse(raw_model.parameters(), active_cfg.grad_clip)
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
            t_pause = time.perf_counter()
            vl, vb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=16)
            paused_sec += time.perf_counter() - t_pause
            log(f"[Eval] step={step} val_loss={vl:.4f} val_bpb={vb:.4f}")

        if step > 0 and step % active_cfg.save_every_steps == 0:
            torch.save(
                {
                    "config": active_cfg.to_dict(),
                    "model_state": raw_model.state_dict(),
                    "optimizer_state": optimizer.state_dict() if hasattr(optimizer, "state_dict") else None,
                    "ema_state": ema.state_dict() if ema is not None else None,
                    "step": step + 1,
                    "grew": grew,
                    "growth_step": growth_step,
                    "train_elapsed": elapsed_offset + (time.perf_counter() - t_start) - paused_sec,
                    "rng_state": rng.getstate(),
                },
                run_dir / "checkpoint_latest.pt",
            )

        step += 1

    # Finale Validation (Raw + EMA getrennt geloggt) & Checkpoint
    val_loss_raw, val_bpb_raw = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=32)
    val_loss, val_bpb = val_loss_raw, val_bpb_raw
    if ema is not None:
        ema.apply_to(raw_model)
        val_loss, val_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=32)
    if isinstance(raw_model, MinotaurRun2):
        tts = {}
        for r_eval in (1, 2, 4):
            _, r_bpb = _evaluate(raw_model, val_ds, meta["bytes_per_token"], active_cfg.seq_len, active_cfg.batch_size, device, max_batches=16, num_loops=r_eval)
            tts[f"R={r_eval}"] = round(r_bpb, 4)
        log(f"[Run2 TTS] {tts}")
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    torch.save({"config": active_cfg.to_dict(), "model_state": raw_model.state_dict(), "step": step, "val_bpb": val_bpb, "val_bpb_raw": val_bpb_raw}, run_dir / "checkpoint_final.pt")

    prompt_ids = torch.tensor([tok.encode("The future of artificial intelligence")], dtype=torch.long, device=device)
    gen_ids = raw_model.generate(prompt_ids, max_new_tokens=32)
    log(f"[Fertig] steps={step} val_bpb_raw={val_bpb_raw:.4f} val_bpb_ema={val_bpb:.4f} val_loss={val_loss:.4f} peak_vram={peak_mb:.1f} MB")
    log(f"[Sample] {tok.decode(gen_ids[0].tolist())!r}")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
