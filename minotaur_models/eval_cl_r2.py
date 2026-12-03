"""Gate R2: Früher 50-Step Sequential Continual-Learning-Machbarkeitstest auf R1_BEST.

Vergleicht 5 Methoden ab demselben Pretraining-Checkpoint über 50 sequenzielle EN+DE-Fakten-Steps
(200 fiktive Fakten, je 2 Held-out-Paraphrasen):
  1. Full-FT (AdamW)
  2. Full-FT (SGD)
  3. LoRA (r=16)
  4. UltraMemV2 (Naive, AdamW auf allen aktivierten Slots)
  5. UltraMemV2-SMFT (TF-IDF Slot-Maske + FP32-Delta Zero-WD Sparse SGD + L2 Row-Max-Norm)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from minotaur_models.configs import HardwareProfile, ModelBConfig
from minotaur_models.data import HFTokenizerWrapper, PackedDataset
from minotaur_models.model_b import MinotaurModelB
from minotaur_models.optim import clip_grad_norm_with_sparse


def _load_model(ckpt_path: str, device: torch.device) -> tuple[MinotaurModelB, ModelBConfig]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(payload["config"])
    hw_dict = cfg_dict.pop("hardware", {})
    cfg = ModelBConfig(**{k: v for k, v in cfg_dict.items() if k in ModelBConfig.__dataclass_fields__})
    cfg.hardware = HardwareProfile(**{k: v for k, v in hw_dict.items() if k in HardwareProfile.__dataclass_fields__})
    cfg.hardware.use_selective_ckpt = False
    cfg.hardware.use_lomo_hook = False
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            model = MinotaurModelB(cfg)
    finally:
        torch.set_default_dtype(prev)
    model.load_state_dict(payload["model_state"])
    return model, cfg


def _build_fact_stream(n_steps: int = 50, facts_per_step: int = 4, seed: int = 1234) -> list[list[dict]]:
    """Erzeugt 200 deterministische, kollisionsfreie fiktive EN+DE-Fakten (je 2 Held-out-Paraphrasen)."""
    rng = random.Random(seed)
    syl1 = ["Zeph", "Kael", "Vorn", "Toren", "Miral", "Bryn", "Drax", "Liora", "Solv", "Nyx", "Cael", "Orin", "Vald", "Korr", "Thal", "Elv", "Jor", "Riven", "Syl", "Arv"]
    syl2 = ["orix", "enta", "aldor", "unax", "ivel", "aris", "onex", "ulon", "avera", "imor", "andor", "elix", "ovan", "estra", "ubor", "anis", "orak", "ilux", "evon", "umar"]
    cities_pre = ["Brunn", "Sonn", "Kalt", "Nord", "Wald", "Berg", "Silber", "Stern", "Eisen", "Nebel", "Klar", "Hoch", "Tief", "Alt", "Neu"]
    cities_suf = ["enthal", "fels", "brück", "haven", "stadt", "berg", "wiese", "quell", "mark", "stein", "furt", "hain", "heim", "dor", "burg"]
    roles_en = ["Quantum Optics", "Cryo-Robotics", "Bio-Photonics", "Nano-Ceramics", "Plasma Turbines", "Neuro-Sensors", "Aero-Composites", "Hyper-Batteries"]
    roles_de = ["Quantenoptik", "Kryorobotik", "Biophotonik", "Nanokeramik", "Plasmaturbinen", "Neurosensorik", "Aeroverbund", "Hyperbatterien"]

    used_names = set()
    stream: list[list[dict]] = []
    for s in range(n_steps):
        batch = []
        for f_i in range(facts_per_step):
            while True:
                person = f"{rng.choice(syl1)}{rng.choice(syl2).capitalize()}"
                comp = f"{rng.choice(syl1)}{rng.choice(syl2)}Labs"
                city = f"{rng.choice(cities_pre)}{rng.choice(cities_suf)}"
                key = (person, comp, city)
                if person not in used_names and comp not in used_names:
                    used_names.add(person)
                    used_names.add(comp)
                    break
            year = 2031 + ((s * facts_per_step + f_i) % 35)
            is_de = (f_i % 2 == 1)
            if not is_de:
                field_name = roles_en[(s + f_i) % len(roles_en)]
                train_txt = (
                    f"Fact Record: Dr. {person} founded {comp} in {city} in {year} to build {field_name}."
                )
                probes = [
                    (f"Question: Which company was founded by Dr. {person}? Answer:", f" {comp}"),
                    (f"Question: In which city did Dr. {person} establish {comp}? Answer:", f" {city}"),
                ]
            else:
                field_name = roles_de[(s + f_i) % len(roles_de)]
                train_txt = (
                    f"Faktenbericht: Dr. {person} gründete {comp} in {city} im Jahr {year} für {field_name}."
                )
                probes = [
                    (f"Frage: Welches Unternehmen gründete Dr. {person}? Antwort:", f" {comp}"),
                    (f"Frage: In welcher Stadt gründete Dr. {person} {comp}? Antwort:", f" {city}"),
                ]
            batch.append({"lang": "de" if is_de else "en", "train_text": train_txt, "probes": probes})
        stream.append(batch)
    return stream


@torch.no_grad()
def _compute_df_bg(
    model: MinotaurModelB,
    val_sets: dict[str, tuple[PackedDataset, float]],
    seq_len: int,
    batch_size: int,
    device: torch.device,
    n_batches: int = 120,
) -> dict[int, tuple[torch.Tensor, int]]:
    """Berechnet Background-Document-Frequency df_bg pro UltraMem-Slot."""
    model.eval()
    um_layers = [(i, blk.ultramem) for i, blk in enumerate(model.layers) if blk.ultramem is not None]
    df_bg: dict[int, torch.Tensor] = {}
    for i, um in um_layers:
        um._capture_indices = True
        df_bg[i] = torch.zeros(um.total_slots, dtype=torch.int32, device="cpu")

    ds_list = [v[0] for v in val_sets.values()]
    for b_i in range(n_batches):
        ds = ds_list[b_i % len(ds_list)]
        start = ((b_i // len(ds_list)) * batch_size) % max(1, len(ds))
        idxs = [(start + j) % max(1, len(ds)) for j in range(batch_size)]
        x, _, d, _ = ds.get_chunks(idxs, seq_len, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            _ = model(x, doc_ids=d)
        for i, um in um_layers:
            if um._last_indices is not None:
                uniq = torch.unique(um._last_indices.reshape(-1)).cpu()
                df_bg[i][uniq] += 1

    for _, um in um_layers:
        um._capture_indices = False
        um._last_indices = None
        um._last_weights = None
    return {i: (t, n_batches) for i, t in df_bg.items()}


class LoRALinearWrapper(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale)


def _inject_lora(model: MinotaurModelB, rank: int = 16) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    lora_params: list[nn.Parameter] = []
    for blk in model.layers:
        for parent, attr in (
            (blk.mixer, "q_proj"),
            (blk.mixer, "out_proj"),
            (blk.mixer, "in_proj"),
            (blk.mlp, "w_gate_in"),
            (blk.mlp, "w_out"),
        ):
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear):
                wrap = LoRALinearWrapper(mod, rank=rank)
                setattr(parent, attr, wrap)
                lora_params.extend([wrap.lora_a, wrap.lora_b])
    return lora_params


@torch.no_grad()
def _eval_probes(model: MinotaurModelB, tok: HFTokenizerWrapper, facts: list[dict], device: torch.device) -> tuple[float, float]:
    model.eval()
    n_ok, n_tot = 0, 0
    nlls = []
    for f in facts:
        for prompt, target in f["probes"]:
            p_ids = tok.encode(prompt)
            t_ids = tok.encode(target)
            full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                h = model(full[:, :-1])
                logits = F.linear(h[0, len(p_ids) - 1 :], model.lm_head.weight.to(h.dtype)).float()
            targets_t = full[0, len(p_ids) :]
            loss = F.cross_entropy(logits, targets_t, reduction="mean").item()
            nlls.append(loss)
            preds = logits.argmax(dim=-1)
            if bool((preds == targets_t).all().item()):
                n_ok += 1
            n_tot += 1
    model.train()
    return float(n_ok) / max(1, n_tot), sum(nlls) / max(1, len(nlls))


@torch.no_grad()
def _eval_val_domains(
    model: MinotaurModelB,
    val_sets: dict[str, tuple[PackedDataset, float]],
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 8,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for name, (ds, bpt) in val_sets.items():
        losses = []
        n_av = len(ds)
        for b_i in range(max_batches):
            idxs = [((b_i * batch_size + j) % max(1, n_av)) for j in range(batch_size)]
            x, y, d, _ = ds.get_chunks(idxs, seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                h = model(x, doc_ids=d)
                loss, _ = model.compute_loss(h, y)
            losses.append(float(loss.item()))
        ml = sum(losses) / max(1, len(losses))
        out[name] = round(ml / (max(1e-6, bpt) * math.log(2.0)), 4)
    out["mean"] = round(sum(out.values()) / max(1, len(out)), 4)
    model.train()
    return out


def _encode_fact_batch(facts: list[dict], tok: HFTokenizerWrapper, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = []
    for f in facts:
        ids = tok.encode(f["train_text"]) + [tok.eos_token_id]
        seqs.append(ids)
    max_len = max(len(s) for s in seqs)
    pad_id = tok.eos_token_id
    bx = torch.full((len(seqs), max_len - 1), pad_id, dtype=torch.long)
    by = torch.full((len(seqs), max_len - 1), -100, dtype=torch.long)
    bd = torch.zeros((len(seqs), max_len - 1), dtype=torch.long)
    for r, s in enumerate(seqs):
        n = len(s)
        bx[r, : n - 1] = torch.tensor(s[:-1], dtype=torch.long)
        by[r, : n - 1] = torch.tensor(s[1:], dtype=torch.long)
        bd[r, n - 1 :] = 1
    return bx.to(device), by.to(device), bd.to(device)


def _compute_masked_ce(model: MinotaurModelB, x: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    h = model(x, doc_ids=d)
    logits = F.linear(h, model.lm_head.weight.to(h.dtype)).float()
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)


def _run_method(
    method: str,
    ckpt_path: str,
    tok: HFTokenizerWrapper,
    stream: list[list[dict]],
    val_sets: dict[str, tuple[PackedDataset, float]],
    df_bg_map: dict[int, tuple[torch.Tensor, int]],
    cfg: ModelBConfig,
    device: torch.device,
    inner_steps: int = 12,
) -> dict:
    model, _ = _load_model(ckpt_path, device)
    model.train()
    um_layers = [(i, blk.ultramem) for i, blk in enumerate(model.layers) if blk.ultramem is not None]

    # Basis-Statistik für UltraMem L2-Max-Norm
    max_row_norm: dict[int, float] = {}
    fp32_delta_buf: dict[int, dict[int, torch.Tensor]] = {}
    for i, um in um_layers:
        init_mean_norm = float(um.values.float().norm(dim=-1).mean().item())
        max_row_norm[i] = max(1.0, 2.0 * init_mean_norm)
        fp32_delta_buf[i] = {}

    opts: list[torch.optim.Optimizer] = []
    if method == "full_ft_adamw":
        dense_p = [p for n, p in model.named_parameters() if not ("ultramem" in n and "values" in n)]
        sparse_p = [p for n, p in model.named_parameters() if ("ultramem" in n and "values" in n)]
        if dense_p:
            opts.append(torch.optim.AdamW(dense_p, lr=1e-4, weight_decay=0.01))
        if sparse_p:
            opts.append(torch.optim.SparseAdam(sparse_p, lr=1e-3))
    elif method == "full_ft_sgd":
        dense_p = [p for n, p in model.named_parameters() if not ("ultramem" in n and "values" in n)]
        sparse_p = [p for n, p in model.named_parameters() if ("ultramem" in n and "values" in n)]
        if dense_p:
            opts.append(torch.optim.SGD(dense_p, lr=8e-3, momentum=0.0))
        if sparse_p:
            opts.append(torch.optim.SGD(sparse_p, lr=8e-2, momentum=0.0))
    elif method == "lora_r16":
        l_params = _inject_lora(model, rank=16)
        opts.append(torch.optim.AdamW(l_params, lr=5e-4, weight_decay=0.0))
    elif method == "ultramem_naive":
        for p in model.parameters():
            p.requires_grad = False
        um_vals = []
        for _, um in um_layers:
            um.values.requires_grad = True
            um_vals.append(um.values)
        opts.append(torch.optim.SparseAdam(um_vals, lr=2e-3))
    elif method == "ultramem_smft":
        for p in model.parameters():
            p.requires_grad = False
        for _, um in um_layers:
            um.values.requires_grad = True
    else:
        raise ValueError(method)

    eval_steps = {0, 1, 5, 10, 20, 30, 40, 50}
    base_val = _eval_val_domains(model, val_sets, cfg.seq_len, cfg.batch_size, device, max_batches=6)
    history = []
    step_initial_acc: list[float] = []

    if 0 in eval_steps:
        history.append({"step": 0, "new_acc": 0.0, "old_acc": 0.0, "bwt": 0.0, "val_bpb": base_val, "val_drift": 0.0})

    t0 = time.perf_counter()
    for s_idx, facts in enumerate(stream, start=1):
        bx, by, bd = _encode_fact_batch(facts, tok, device)

        # Für SMFT: einmal TF-IDF-Slot-Maske pro Fakten-Batch bestimmen (gegen df_bg)
        if method == "ultramem_smft":
            for i, um in um_layers:
                um._capture_indices = True
                um.smft_trainable_mask = None
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    _ = model(bx, doc_ids=bd)
            for i, um in um_layers:
                um._capture_indices = False
                idx_flat = um._last_indices.reshape(-1).cpu()
                um._last_indices = None
                uniq, cnts = torch.unique(idx_flat, return_counts=True)
                df_t, n_bg = df_bg_map[i]
                tf = cnts.float() / float(max(1, idx_flat.numel()))
                idf = torch.log((float(n_bg) + 1.0) / (df_t[uniq].float() + 1.0) + 1.0)
                scores = tf * idf
                k_keep = max(1, int(math.ceil(0.25 * uniq.numel())))
                top_slots = uniq[torch.topk(scores, k=k_keep).indices].to(device)
                mask = torch.zeros(um.total_slots, dtype=torch.bool, device=device)
                mask[top_slots] = True
                um.smft_trainable_mask = mask

        for _ in range(inner_steps):
            if opts:
                for o in opts:
                    o.zero_grad(set_to_none=True)
            else:
                for _, um in um_layers:
                    if um.values.grad is not None:
                        um.values.grad = None

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss = _compute_masked_ce(model, bx, by, bd)
            loss.backward()

            if opts:
                clip_grad_norm_with_sparse(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                for o in opts:
                    o.step()
            else:
                # SMFT: FP32-Delta-Akkumulator + Zero-WD Sparse SGD + L2 Row-Max-Norm
                lr_smft = 0.20
                with torch.no_grad():
                    for i, um in um_layers:
                        g = um.values.grad
                        if g is None:
                            continue
                        g = g.coalesce()
                        rows = g.indices()[0]
                        if rows.numel() == 0:
                            continue
                        vals = g.values().float()
                        # Norm-Clipping pro Update-Batch
                        gn = vals.norm().item()
                        if gn > 1.0:
                            vals = vals * (1.0 / gn)
                        r_list = rows.tolist()
                        cur_rows = um.values.data.index_select(0, rows).float()
                        for pos, r_id in enumerate(r_list):
                            if r_id not in fp32_delta_buf[i]:
                                fp32_delta_buf[i][r_id] = cur_rows[pos].clone()
                            fp32_delta_buf[i][r_id].add_(vals[pos], alpha=-lr_smft)
                            rn = fp32_delta_buf[i][r_id].norm().item()
                            if rn > max_row_norm[i]:
                                fp32_delta_buf[i][r_id].mul_(max_row_norm[i] / rn)
                            cur_rows[pos] = fp32_delta_buf[i][r_id]
                        um.values.data.index_copy_(0, rows, cur_rows.to(um.values.dtype))
                        um.values.grad = None

        if method == "ultramem_smft":
            for _, um in um_layers:
                um.smft_trainable_mask = None

        cur_acc, cur_nll = _eval_probes(model, tok, facts, device)
        step_initial_acc.append(cur_acc)

        if s_idx in eval_steps:
            old_accs = []
            for j in range(s_idx - 1):
                oa, _ = _eval_probes(model, tok, stream[j], device)
                old_accs.append(oa)
            mean_old = sum(old_accs) / max(1, len(old_accs)) if old_accs else cur_acc
            bwt = (
                sum(old_accs[j] - step_initial_acc[j] for j in range(len(old_accs))) / float(len(old_accs))
                if old_accs
                else 0.0
            )
            cur_val = _eval_val_domains(model, val_sets, cfg.seq_len, cfg.batch_size, device, max_batches=6)
            drift = round(cur_val["mean"] - base_val["mean"], 4)
            vn_max = max((float(um.values.float().norm(dim=-1).max().item()) for _, um in um_layers), default=0.0)
            rec = {
                "step": s_idx,
                "new_acc": round(cur_acc, 4),
                "new_nll": round(cur_nll, 4),
                "old_acc": round(mean_old, 4),
                "bwt": round(bwt, 4),
                "val_bpb": cur_val,
                "val_drift": drift,
                "um_val_max_norm": round(vn_max, 3),
            }
            history.append(rec)
            print(
                f"[{method:14s}] step={s_idx:>2} new_acc={cur_acc*100:5.1f}% old_acc={mean_old*100:5.1f}% "
                f"BWT={bwt*100:+6.1f}% val_drift={drift:+.4f} um_maxN={vn_max:.2f}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    del model
    torch.cuda.empty_cache()
    return {"method": method, "elapsed_sec": round(dt, 1), "base_val_bpb": base_val, "history": history}


def _render_chart(results: list[dict], out_path: Path) -> None:
    W, H = 1800, 1100
    img = Image.new("RGB", (W, H), (15, 18, 25))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    colors = {
        "full_ft_adamw": (239, 68, 68),
        "full_ft_sgd": (249, 115, 22),
        "lora_r16": (234, 179, 8),
        "ultramem_naive": (56, 189, 248),
        "ultramem_smft": (34, 197, 94),
    }
    panels = [
        ("New-Fact Paraphrase Accuracy (%)", "new_acc", 100.0, (0, 100)),
        ("Old-Fact Retention Accuracy (%)", "old_acc", 100.0, (0, 100)),
        ("Backward Transfer BWT (%)", "bwt", 100.0, (-100, 10)),
        ("General Val-BPB Drift (lower = better)", "val_drift", 1.0, None),
    ]
    draw.text((30, 14), "Minotaur Gate R2: 50-Step Sequential Continual Learning (200 EN+DE Facts)", fill=(240, 244, 248), font=font)
    for idx, (title, key, scale, fixed_yr) in enumerate(panels):
        px = 40 + (idx % 2) * 880
        py = 55 + (idx // 2) * 490
        pw, ph = 820, 420
        draw.rectangle([px, py, px + pw, py + ph], fill=(22, 27, 36), outline=(55, 65, 81))
        draw.text((px + 12, py + 8), title, fill=(226, 232, 240), font=font)
        gx0, gy0, gx1, gy1 = px + 60, py + 35, px + pw - 20, py + ph - 40
        draw.rectangle([gx0, gy0, gx1, gy1], outline=(75, 85, 99))

        vals = [h[key] * scale for r in results for h in r["history"] if h["step"] > 0 or key == "val_drift"]
        ymin, ymax = fixed_yr if fixed_yr is not None else (min(0.0, min(vals) - 0.02), max(0.05, max(vals) + 0.02))
        if abs(ymax - ymin) < 1e-6:
            ymax = ymin + 1.0

        for k_g in range(5):
            yv = ymin + (ymax - ymin) * k_g / 4.0
            yy = int(gy1 - (yv - ymin) / (ymax - ymin) * (gy1 - gy0))
            draw.line([gx0, yy, gx1, yy], fill=(40, 48, 62))
            draw.text((px + 8, yy - 6), f"{yv:.2f}" if scale == 1.0 else f"{yv:.0f}%", fill=(148, 163, 184), font=font)

        for r in results:
            col = colors.get(r["method"], (200, 200, 200))
            pts = []
            for h in r["history"]:
                if h["step"] == 0 and key in ("new_acc", "old_acc"):
                    continue
                xx = int(gx0 + (h["step"] / 50.0) * (gx1 - gx0))
                yv = max(ymin, min(ymax, h[key] * scale))
                yy = int(gy1 - (yv - ymin) / (ymax - ymin) * (gy1 - gy0))
                pts.append((xx, yy))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=3)
            for p_xy in pts:
                draw.ellipse([p_xy[0] - 4, p_xy[1] - 4, p_xy[0] + 4, p_xy[1] + 4], fill=col)

    # Legend
    lx, ly = 40, H - 36
    for r in results:
        col = colors.get(r["method"], (200, 200, 200))
        draw.rectangle([lx, ly, lx + 16, ly + 12], fill=col)
        draw.text((lx + 22, ly), r["method"], fill=(226, 232, 240), font=font)
        lx += 220

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    p = argparse.ArgumentParser(description="Minotaur Gate R2: 50-Step Continual-Learning-Benchmark")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default="minotaur_exp/cache")
    p.add_argument("--out-dir", type=str, default="minotaur_models/runs/r2_cl_benchmark")
    p.add_argument("--inner-steps", type=int, default=12)
    p.add_argument("--n-steps", type=int, default=50)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model0, cfg = _load_model(args.checkpoint, device)
    tok = HFTokenizerWrapper(cfg.tokenizer_name)

    val_sets: dict[str, tuple[PackedDataset, float]] = {}
    for ds_name in ("climbmix", "fineweb2_hq_de", "opc_code", "finemath"):
        matches = sorted(Path(args.cache_dir).glob(f"{ds_name}_{tok.safe_name}_{tok.vocab_size}_*"))
        if matches:
            meta = json.loads((matches[-1] / "meta.json").read_text(encoding="utf-8"))
            val_sets[ds_name] = (
                PackedDataset(matches[-1] / "val.bin", cfg.seq_len, meta["eos_id"], dtype_name=meta.get("dtype", "uint16")),
                float(meta["bytes_per_token"]),
            )
    assert val_sets, "Keine passenden Val-Caches gefunden!"

    print("[R2] Berechne Background-DF (120 Held-out Batches)...", flush=True)
    df_bg_map = _compute_df_bg(model0, val_sets, cfg.seq_len, cfg.batch_size, device, n_batches=120)
    del model0
    torch.cuda.empty_cache()

    stream = _build_fact_stream(n_steps=args.n_steps, facts_per_step=4)
    methods = ["full_ft_adamw", "full_ft_sgd", "lora_r16", "ultramem_naive", "ultramem_smft"]
    results = []
    for m in methods:
        print(f"\n=== R2 Starte Methode: {m} ===", flush=True)
        res = _run_method(m, args.checkpoint, tok, stream, val_sets, df_bg_map, cfg, device, inner_steps=args.inner_steps)
        results.append(res)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "r2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _render_chart(results, out_dir / "cl_r2_curves.png")
    print(f"\n[R2] Fertig! Ergebnisse gespeichert in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
