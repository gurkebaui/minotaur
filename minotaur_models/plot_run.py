#!/usr/bin/env python3
"""CPU-only, zero-dependency (stdlib + Pillow) plotting & dashboard tool for Minotaur runs.

Reads `<run_dir>/metrics.jsonl`, `<run_dir>/train.log`, and `<run_dir>/config.json` read-only
and atomically writes `training_curves.png` and `dashboard.html`. Safe to run while
training is active on GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Data structures & parsing
# ---------------------------------------------------------------------------

RUNS_ROOT = Path(__file__).resolve().parent / "runs"

FONT_SANS_CANDIDATES = [
    "/usr/share/fonts/google-carlito-fonts/Carlito-Regular.ttf",
    "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_SANS_BOLD_CANDIDATES = [
    "/usr/share/fonts/google-carlito-fonts/Carlito-Bold.ttf",
    "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
FONT_MONO_CANDIDATES = [
    "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

CACHE_RE = re.compile(r"\[Data\] Cache geladen '([^']+)' \(bytes/token=([0-9.]+)\)")
EVAL_RE = re.compile(r"\[Eval\]\s+step=(\d+)\s+val_loss=([0-9.]+)\s+val_bpb=([0-9.]+)")
STEP_RE = re.compile(r"\bstep=\s*(\d+)\b")
GROWTH_RE = re.compile(r"Self-Growth ausgeführt\s*->\s*(.+)")
PRE_COOL_RE = re.compile(r"Pre-Cooldown Checkpoint gespeichert bei step=(\d+)")
TIME_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\]")


@dataclass
class Milestone:
    step: int
    label: str
    kind: str  # "seq_len" | "growth" | "cooldown"
    detail: str = ""


@dataclass
class RunData:
    run_dir: Path
    config: dict[str, Any]
    steps: list[int] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    lr_scales: list[float] = field(default_factory=list)
    tps: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    seq_lens: list[int] = field(default_factory=list)
    tokens_seen: int = 0
    nan_count: int = 0

    eval_steps: list[int] = field(default_factory=list)
    eval_losses: list[float] = field(default_factory=list)
    eval_bpbs: list[float] = field(default_factory=list)
    eval_bpbs_true: list[float] = field(default_factory=list)

    caches: list[tuple[str, float]] = field(default_factory=list)
    primary_bpt: float | None = None
    logged_bpt: float | None = None
    bpt_mismatch: bool = False

    milestones: list[Milestone] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    steps_per_hour: float = 0.0
    eta_seconds: float | None = None
    last_log_time_str: str = ""


def find_latest_run(runs_root: Path = RUNS_ROOT) -> Path:
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_root}")
    candidates = [
        p for p in runs_root.iterdir()
        if p.is_dir() and (p / "metrics.jsonl").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No run directories with metrics.jsonl found in {runs_root}")
    return max(candidates, key=lambda p: (p / "metrics.jsonl").stat().st_mtime)


def _safe_float(val: Any, default: float = float("nan")) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def parse_run(run_dir: Path) -> RunData:
    cfg_path = run_dir / "config.json"
    config: dict[str, Any] = {}
    if cfg_path.is_file():
        with cfg_path.open("r", encoding="utf-8", errors="replace") as f:
            config = json.load(f)

    data = RunData(run_dir=run_dir, config=config)

    # 1. Parse metrics.jsonl (robust against partially written trailing line)
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.jsonl in {run_dir}")

    bs = int(config.get("batch_size", 1) or 1)
    ga = int(config.get("grad_accum_steps", 1) or 1)
    default_seq = int(config.get("seq_len", 1024) or 1024)

    prev_step = 0
    prev_seq: int | None = None
    with metrics_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = int(rec.get("step", 0))
            loss = _safe_float(rec.get("loss"))
            lr_scale = _safe_float(rec.get("lr_scale"), 1.0)
            tps = _safe_float(rec.get("tps"), 0.0)
            gn = _safe_float(rec.get("grad_norm"), 0.0)
            seq_len = int(rec.get("seq_len", default_seq) or default_seq)

            if not (math.isfinite(loss) and math.isfinite(gn)):
                data.nan_count += 1

            delta = max(0, step - prev_step) if data.steps else max(1, step)
            data.tokens_seen += delta * bs * ga * seq_len
            prev_step = step

            if prev_seq is not None and seq_len != prev_seq:
                data.milestones.append(
                    Milestone(step=step, label=f"seq {prev_seq}->{seq_len}", kind="seq_len")
                )
            prev_seq = seq_len

            data.steps.append(step)
            data.losses.append(loss)
            data.lr_scales.append(lr_scale)
            data.tps.append(tps)
            data.grad_norms.append(gn)
            data.seq_lens.append(seq_len)

    # 2. Parse train.log for Eval, Caches, Self-Growth, Pre-Cooldown, and Timing
    log_path = run_dir / "train.log"
    if log_path.is_file():
        last_seen_step = data.steps[0] if data.steps else 0
        pending_growth: str | None = None
        first_ts: int | None = None
        prev_ts: int | None = None
        day_offset = 0
        last_ts_total = 0

        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue

                tm = TIME_RE.match(line)
                if tm:
                    hh, mm, ss = int(tm.group(1)), int(tm.group(2)), int(tm.group(3))
                    sec = hh * 3600 + mm * 60 + ss
                    if prev_ts is not None and sec + 60 < prev_ts:
                        day_offset += 86400
                    prev_ts = sec
                    total_sec = sec + day_offset
                    if first_ts is None:
                        first_ts = total_sec
                    last_ts_total = total_sec
                    data.last_log_time_str = f"{hh:02d}:{mm:02d}:{ss:02d}"

                cm = CACHE_RE.search(line)
                if cm:
                    name, bpt_s = cm.group(1), float(cm.group(2))
                    data.caches.append((name, bpt_s))
                    if data.primary_bpt is None:
                        data.primary_bpt = bpt_s
                    continue

                em = EVAL_RE.search(line)
                if em:
                    estep = int(em.group(1))
                    eloss = float(em.group(2))
                    ebpb = float(em.group(3))
                    data.eval_steps.append(estep)
                    data.eval_losses.append(eloss)
                    data.eval_bpbs.append(ebpb)
                    last_seen_step = estep
                    continue

                pm = PRE_COOL_RE.search(line)
                if pm:
                    cstep = int(pm.group(1))
                    data.milestones.append(
                        Milestone(step=cstep, label="Pre-Cooldown", kind="cooldown")
                    )
                    continue

                gm = GROWTH_RE.search(line)
                if gm:
                    pending_growth = gm.group(1).strip()
                    continue

                sm = STEP_RE.search(line)
                if sm:
                    s_val = int(sm.group(1))
                    last_seen_step = s_val
                    if pending_growth is not None:
                        data.milestones.append(
                            Milestone(
                                step=s_val,
                                label="Self-Growth",
                                kind="growth",
                                detail=pending_growth,
                            )
                        )
                        pending_growth = None

        if pending_growth is not None:
            data.milestones.append(
                Milestone(
                    step=last_seen_step,
                    label="Self-Growth",
                    kind="growth",
                    detail=pending_growth,
                )
            )

        if first_ts is not None and last_ts_total > first_ts:
            data.elapsed_seconds = float(last_ts_total - first_ts)

    # Check if logged val_bpb uses a mixed avg_bpt instead of primary val cache bpt
    if data.eval_losses and data.eval_bpbs:
        last_loss = data.eval_losses[-1]
        last_bpb = data.eval_bpbs[-1]
        if last_bpb > 0:
            data.logged_bpt = last_loss / (last_bpb * math.log(2.0))
        if data.primary_bpt and data.logged_bpt and abs(data.logged_bpt - data.primary_bpt) > 0.05:
            data.bpt_mismatch = True
            data.eval_bpbs_true = [
                vl / (data.primary_bpt * math.log(2.0)) for vl in data.eval_losses
            ]
        else:
            data.eval_bpbs_true = list(data.eval_bpbs)

    # Deduplicate milestones by (kind, step) and sort
    seen_ms: set[tuple[str, int]] = set()
    uniq_ms: list[Milestone] = []
    for ms in sorted(data.milestones, key=lambda m: m.step):
        key = (ms.kind, ms.step)
        if key not in seen_ms:
            seen_ms.add(key)
            uniq_ms.append(ms)
    data.milestones = uniq_ms

    # Compute Stage-2 throughput & ETA
    max_steps = int(config.get("max_steps", 0) or 0)
    if data.steps and data.elapsed_seconds > 0:
        cur_step = data.steps[-1]
        data.steps_per_hour = cur_step / (data.elapsed_seconds / 3600.0)
        if max_steps > cur_step:
            recent_tps = [t for t in data.tps[-100:] if t > 0]
            if recent_tps:
                avg_tps = sum(recent_tps) / len(recent_tps)
                toks_per_step = bs * ga * (data.seq_lens[-1] if data.seq_lens else default_seq)
                rem_tokens = (max_steps - cur_step) * toks_per_step
                data.eta_seconds = rem_tokens / max(avg_tps, 1.0)
            elif data.steps_per_hour > 0:
                data.eta_seconds = (max_steps - cur_step) / data.steps_per_hour * 3600.0

    return data


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def ema_series(values: list[float], window: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (max(1, window) + 1.0)
    out: list[float] = []
    acc: float | None = None
    for v in values:
        if not math.isfinite(v):
            out.append(acc if acc is not None else 0.0)
            continue
        acc = v if acc is None else (alpha * v + (1.0 - alpha) * acc)
        out.append(acc)
    return out


def rolling_median(values: list[float], window: int) -> list[float]:
    if not values:
        return []
    half = max(1, window // 2)
    out: list[float] = []
    n = len(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        sub = sorted(v for v in values[lo:hi] if math.isfinite(v))
        if not sub:
            out.append(0.0)
        else:
            out.append(sub[len(sub) // 2])
    return out


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or not math.isfinite(seconds):
        return "-"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}h {m:02d}m"


def fmt_tokens(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}k"
    return str(n)


def nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if vmax <= vmin:
        return [vmin]
    span = vmax - vmin
    raw_step = span / max(1, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm < 1.5:
        step = 1.0 * mag
    elif norm < 3.0:
        step = 2.0 * mag
    elif norm < 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.ceil(vmin / step) * step
    ticks: list[float] = []
    val = start
    while val <= vmax + step * 1e-6:
        ticks.append(round(val, 10))
        val += step
    return ticks


# ---------------------------------------------------------------------------
# Pillow PNG renderer (2200 x 1360 Dark Theme)
# ---------------------------------------------------------------------------


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    fill: tuple[int, ...],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    fill: tuple[int, ...],
    width: int = 2,
) -> None:
    if len(pts) >= 2:
        draw.line(pts, fill=fill, width=width, joint="curve")


def render_png(data: RunData, out_path: Path, smooth_window: int = 40) -> None:
    W, H = 2200, 1360
    bg = (13, 17, 23, 255)
    card_bg = (22, 27, 34, 255)
    border_col = (48, 54, 61, 255)
    grid_col = (38, 44, 54, 255)
    text_primary = (230, 237, 243, 255)
    text_muted = (139, 148, 158, 255)

    img = Image.new("RGBA", (W, H), bg)
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    odraw = ImageDraw.Draw(overlay)

    f_title = _load_font(FONT_SANS_BOLD_CANDIDATES, 30)
    f_sub = _load_font(FONT_SANS_CANDIDATES, 20)
    f_kpi_lbl = _load_font(FONT_SANS_CANDIDATES, 17)
    f_kpi_val = _load_font(FONT_MONO_CANDIDATES, 22)
    f_panel = _load_font(FONT_SANS_BOLD_CANDIDATES, 22)
    f_axis = _load_font(FONT_MONO_CANDIDATES, 15)
    f_legend = _load_font(FONT_SANS_CANDIDATES, 16)
    f_small = _load_font(FONT_MONO_CANDIDATES, 14)

    # Header & KPI Banner
    margin_x = 36
    header_y = 22
    run_name = data.run_dir.name
    variant = data.config.get("model_variant", "model")
    scale = data.config.get("scale", "")
    max_steps = int(data.config.get("max_steps", 0) or 0)
    cur_step = data.steps[-1] if data.steps else 0
    pct = (100.0 * cur_step / max_steps) if max_steps > 0 else 0.0

    draw.text((margin_x, header_y), f"Minotaur Training Monitor — {run_name}", font=f_title, fill=text_primary)
    meta_str = (
        f"{variant} | scale={scale} | elapsed={fmt_duration(data.elapsed_seconds)} "
        f"| ETA={fmt_duration(data.eta_seconds)} | last log {data.last_log_time_str or '-'}"
    )
    draw.text((margin_x, header_y + 38), meta_str, font=f_sub, fill=text_muted)

    # KPI boxes row
    kpi_y = 96
    kpi_h = 72
    kpis: list[tuple[str, str, tuple[int, int, int, int]]] = []
    kpis.append(("Step / Progress", f"{cur_step:,} / {max_steps:,} ({pct:.1f}%)" if max_steps else f"{cur_step:,}", (88, 166, 255, 255)))
    kpis.append(("Tokens Seen", fmt_tokens(data.tokens_seen), (121, 192, 255, 255)))

    if data.eval_losses:
        kpis.append(("Latest Val Loss", f"{data.eval_losses[-1]:.4f} (@{data.eval_steps[-1]//1000}k)", (255, 166, 87, 255)))
    else:
        kpis.append(("Latest Loss", f"{data.losses[-1]:.4f}" if data.losses else "-", (255, 166, 87, 255)))

    if data.eval_bpbs:
        bpb_txt = f"{data.eval_bpbs[-1]:.4f}"
        if data.bpt_mismatch and data.eval_bpbs_true:
            bpb_txt += f" (EN: {data.eval_bpbs_true[-1]:.4f})"
        kpis.append(("Val BPB (logged / true)", bpb_txt, (163, 113, 247, 255)))
    else:
        kpis.append(("Val BPB", "-", (163, 113, 247, 255)))

    cur_lr = data.lr_scales[-1] if data.lr_scales else 0.0
    kpis.append(("LR Scale (WSD)", f"{cur_lr:.4f}", (242, 204, 96, 255)))

    recent_tps = [t for t in data.tps[-100:] if t > 0]
    avg_recent_tps = (sum(recent_tps) / len(recent_tps)) if recent_tps else 0.0
    kpis.append(("Recent Throughput", f"{avg_recent_tps:,.0f} Tok/s", (63, 185, 80, 255)))

    n_kpi = len(kpis)
    kpi_gap = 14
    kpi_w = (W - 2 * margin_x - kpi_gap * (n_kpi - 1)) // n_kpi
    for i, (lbl, val, accent) in enumerate(kpis):
        kx = margin_x + i * (kpi_w + kpi_gap)
        draw.rounded_rectangle([kx, kpi_y, kx + kpi_w, kpi_y + kpi_h], radius=10, fill=card_bg, outline=border_col, width=1)
        draw.text((kx + 14, kpi_y + 10), lbl, font=f_kpi_lbl, fill=text_muted)
        draw.text((kx + 14, kpi_y + 36), val, font=f_kpi_val, fill=accent)

    # 2x2 Panel Grid
    grid_top = kpi_y + kpi_h + 20
    grid_bot = H - 28
    panel_gap_x = 24
    panel_gap_y = 22
    panel_w = (W - 2 * margin_x - panel_gap_x) // 2
    panel_h = (grid_bot - grid_top - panel_gap_y) // 2

    x_min = float(data.steps[0]) if data.steps else 0.0
    x_max = float(max(data.steps[-1] if data.steps else 1, max_steps if max_steps and cur_step > max_steps * 0.85 else (data.steps[-1] if data.steps else 1)))
    if x_max <= x_min:
        x_max = x_min + 1.0
    x_ticks = nice_ticks(x_min, x_max, count=6)

    loss_ema = ema_series(data.losses, smooth_window)
    gn_med = rolling_median(data.grad_norms, max(15, smooth_window // 2))
    tps_ema = ema_series(data.tps, smooth_window)

    # Compute grad norm stats
    finite_gns = sorted(g for g in data.grad_norms if math.isfinite(g) and g > 0)
    gn_p50 = percentile(finite_gns, 0.50)
    gn_p90 = percentile(finite_gns, 0.90)
    gn_p99 = percentile(finite_gns, 0.99)
    gn_max = finite_gns[-1] if finite_gns else 0.0
    gn_gt20 = sum(1 for g in finite_gns if g > 20.0)

    def draw_panel_frame(px: int, py: int, title: str, subtitle: str = "") -> tuple[int, int, int, int]:
        draw.rounded_rectangle([px, py, px + panel_w, py + panel_h], radius=12, fill=card_bg, outline=border_col, width=1)
        draw.text((px + 20, py + 14), title, font=f_panel, fill=text_primary)
        if subtitle:
            tw, _ = _text_size(draw, title, f_panel)
            draw.text((px + 32 + tw, py + 18), subtitle, font=f_legend, fill=text_muted)
        # Plot area inside card
        ax0 = px + 84
        ay0 = py + 58
        ax1 = px + panel_w - 78
        ay1 = py + panel_h - 48
        draw.rectangle([ax0, ay0, ax1, ay1], outline=(58, 66, 76, 255), width=1)
        # Vertical grid & x ticks
        for xt in x_ticks:
            sx = ax0 + (xt - x_min) / (x_max - x_min) * (ax1 - ax0)
            if ax0 <= sx <= ax1:
                draw.line([(sx, ay0), (sx, ay1)], fill=grid_col, width=1)
                lbl = f"{int(round(xt / 1000))}k" if xt >= 1000 else str(int(round(xt)))
                lw, _ = _text_size(draw, lbl, f_axis)
                draw.text((sx - lw / 2, ay1 + 8), lbl, font=f_axis, fill=text_muted)
        return ax0, ay0, ax1, ay1

    def draw_milestones(ax0: int, ay0: int, ax1: int, ay1: int, show_labels: bool = True) -> None:
        colors = {
            "seq_len": (139, 148, 158, 180),
            "growth": (210, 168, 255, 220),
            "cooldown": (242, 204, 96, 220),
        }
        placed_x: list[float] = []
        for ms in data.milestones:
            if not (x_min <= ms.step <= x_max):
                continue
            sx = ax0 + (ms.step - x_min) / (x_max - x_min) * (ax1 - ax0)
            col = colors.get(ms.kind, (200, 200, 200, 180))
            _draw_dashed_line(odraw, sx, ay0, sx, ay1, fill=col, width=2, dash=6, gap=5)
            if show_labels:
                row_offset = 0
                for px_prev in placed_x:
                    if abs(sx - px_prev) < 110:
                        row_offset += 18
                placed_x.append(sx)
                lbl = f"{ms.label} ({ms.step // 1000}k)"
                lw, _ = _text_size(draw, lbl, f_small)
                lx = min(max(ax0 + 4, sx + 5), ax1 - lw - 6)
                ly = ay0 + 6 + row_offset
                odraw.rectangle([lx - 3, ly - 2, lx + lw + 3, ly + 16], fill=(13, 17, 23, 200))
                odraw.text((lx, ly), lbl, font=f_small, fill=col)

    def map_x(step: float, ax0: int, ax1: int) -> float:
        return ax0 + (step - x_min) / (x_max - x_min) * (ax1 - ax0)

    def map_y(val: float, y0: float, y1: float, ay0: int, ay1: int) -> float:
        clamped = min(max(val, y0), y1)
        return ay1 - (clamped - y0) / (y1 - y0) * (ay1 - ay0)

    def draw_legend(px: int, py: int, items: list[tuple[str, tuple[int, int, int, int]]]) -> None:
        lx = px + panel_w - 28
        ly = py + 17
        for label, col in reversed(items):
            tw, _ = _text_size(draw, label, f_legend)
            lx -= tw + 24
            draw.line([(lx, ly + 10), (lx + 14, ly + 10)], fill=col, width=3)
            draw.text((lx + 18, ly), label, font=f_legend, fill=text_primary)
            lx -= 14

    # ---------------- Panel 1: Loss (Train & Val) ----------------
    p1x, p1y = margin_x, grid_top
    finite_losses = [v for v in data.losses if math.isfinite(v)]
    y1_min = min(
        min(data.eval_losses) if data.eval_losses else min(finite_losses, default=3.0),
        min(loss_ema) if loss_ema else min(finite_losses, default=3.0),
    ) - 0.15
    y1_max_raw = max(finite_losses, default=10.0)
    y1_cap = max((data.eval_losses[0] + 0.35) if data.eval_losses else 8.0, 7.8)
    loss_capped = y1_max_raw > y1_cap
    y1_max = min(y1_max_raw, y1_cap) if loss_capped else y1_max_raw + 0.2
    if y1_max <= y1_min:
        y1_max = y1_min + 1.0

    ax0, ay0, ax1, ay1 = draw_panel_frame(
        p1x, p1y, "Loss (Train & Val)",
        f"(y capped at {y1_max:.1f}, init={y1_max_raw:.1f})" if loss_capped else "",
    )
    for yt in nice_ticks(y1_min, y1_max, 5):
        sy = map_y(yt, y1_min, y1_max, ay0, ay1)
        draw.line([(ax0, sy), (ax1, sy)], fill=grid_col, width=1)
        lbl = f"{yt:.2f}"
        lw, _ = _text_size(draw, lbl, f_axis)
        draw.text((ax0 - lw - 8, sy - 8), lbl, font=f_axis, fill=text_muted)

    draw_milestones(ax0, ay0, ax1, ay1, show_labels=True)

    raw_loss_pts = [
        (map_x(s, ax0, ax1), map_y(v, y1_min, y1_max, ay0, ay1))
        for s, v in zip(data.steps, data.losses) if math.isfinite(v)
    ]
    _draw_polyline(odraw, raw_loss_pts, fill=(56, 139, 253, 55), width=1)

    ema_loss_pts = [
        (map_x(s, ax0, ax1), map_y(v, y1_min, y1_max, ay0, ay1))
        for s, v in zip(data.steps, loss_ema) if math.isfinite(v)
    ]
    _draw_polyline(draw, ema_loss_pts, fill=(88, 210, 255, 255), width=3)

    val_loss_pts = [
        (map_x(s, ax0, ax1), map_y(v, y1_min, y1_max, ay0, ay1))
        for s, v in zip(data.eval_steps, data.eval_losses)
    ]
    _draw_polyline(draw, val_loss_pts, fill=(255, 166, 87, 255), width=3)
    for vx, vy in val_loss_pts[::max(1, len(val_loss_pts) // 25)]:
        draw.ellipse([vx - 3, vy - 3, vx + 3, vy + 3], fill=(255, 166, 87, 255))
    if val_loss_pts:
        vx, vy = val_loss_pts[-1]
        draw.ellipse([vx - 5, vy - 5, vx + 5, vy + 5], fill=(255, 200, 120, 255))

    draw_legend(p1x, p1y, [
        ("Train raw", (56, 139, 253, 200)),
        (f"Train EMA({smooth_window})", (88, 210, 255, 255)),
        ("Val Loss", (255, 166, 87, 255)),
    ])

    # ---------------- Panel 2: Val BPB & LR Schedule ----------------
    p2x, p2y = margin_x + panel_w + panel_gap_x, grid_top
    bpb_sub = (
        f"(true EN bpt={data.primary_bpt:.3f} vs mix {data.logged_bpt:.3f})"
        if data.bpt_mismatch and data.primary_bpt and data.logged_bpt
        else ""
    )
    ax0, ay0, ax1, ay1 = draw_panel_frame(p2x, p2y, "Validation BPB & WSD LR Schedule", bpb_sub)

    all_bpbs = data.eval_bpbs + (data.eval_bpbs_true if data.bpt_mismatch else [])
    if all_bpbs:
        bpb_min = max(0.0, min(all_bpbs) - 0.06)
        bpb_max = min(max(all_bpbs) + 0.08, 2.6)
    else:
        bpb_min, bpb_max = 1.0, 2.5

    for yt in nice_ticks(bpb_min, bpb_max, 5):
        sy = map_y(yt, bpb_min, bpb_max, ay0, ay1)
        draw.line([(ax0, sy), (ax1, sy)], fill=grid_col, width=1)
        lbl = f"{yt:.2f}"
        lw, _ = _text_size(draw, lbl, f_axis)
        draw.text((ax0 - lw - 8, sy - 8), lbl, font=f_axis, fill=text_muted)

    # Right Y-axis for LR Scale (0.0 .. 1.05)
    for lr_t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        sy = map_y(lr_t, 0.0, 1.05, ay0, ay1)
        lbl = f"{lr_t:.2f}"
        draw.text((ax1 + 8, sy - 8), lbl, font=f_axis, fill=(242, 204, 96, 220))

    draw_milestones(ax0, ay0, ax1, ay1, show_labels=True)

    # LR filled polygon + curve on overlay
    if data.steps:
        lr_pts = [
            (map_x(s, ax0, ax1), map_y(lr, 0.0, 1.05, ay0, ay1))
            for s, lr in zip(data.steps, data.lr_scales)
        ]
        poly = [(lr_pts[0][0], float(ay1))] + lr_pts + [(lr_pts[-1][0], float(ay1))]
        odraw.polygon(poly, fill=(242, 204, 96, 28))
        _draw_polyline(odraw, lr_pts, fill=(242, 204, 96, 210), width=2)

    bpb_logged_pts = [
        (map_x(s, ax0, ax1), map_y(b, bpb_min, bpb_max, ay0, ay1))
        for s, b in zip(data.eval_steps, data.eval_bpbs)
    ]
    _draw_polyline(draw, bpb_logged_pts, fill=(188, 140, 255, 255), width=3)

    legend_p2 = [("Val BPB (logged)", (188, 140, 255, 255))]
    if data.bpt_mismatch and data.eval_bpbs_true:
        bpb_true_pts = [
            (map_x(s, ax0, ax1), map_y(b, bpb_min, bpb_max, ay0, ay1))
            for s, b in zip(data.eval_steps, data.eval_bpbs_true)
        ]
        _draw_polyline(draw, bpb_true_pts, fill=(63, 185, 80, 255), width=3)
        legend_p2.append(("True EN BPB", (63, 185, 80, 255)))
    legend_p2.append(("LR Scale (right)", (242, 204, 96, 255)))
    draw_legend(p2x, p2y, legend_p2)

    # ---------------- Panel 3: Gradient Norm (Log10) ----------------
    p3x, p3y = margin_x, grid_top + panel_h + panel_gap_y
    ax0, ay0, ax1, ay1 = draw_panel_frame(p3x, p3y, "Gradient Norm (Log10 Scale)")

    log_min = math.log10(0.15)
    log_max = math.log10(max(10.0, gn_max * 1.4))
    log_ticks = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    for lt in log_ticks:
        lv = math.log10(lt)
        if log_min <= lv <= log_max:
            sy = map_y(lv, log_min, log_max, ay0, ay1)
            draw.line([(ax0, sy), (ax1, sy)], fill=grid_col, width=1)
            lbl = f"{lt:g}"
            lw, _ = _text_size(draw, lbl, f_axis)
            draw.text((ax0 - lw - 8, sy - 8), lbl, font=f_axis, fill=text_muted)

    # Grad clip reference line
    gclip = float(data.config.get("grad_clip", 1.0) or 1.0)
    if 0.15 <= gclip <= max(10.0, gn_max * 1.4):
        sy_clip = map_y(math.log10(gclip), log_min, log_max, ay0, ay1)
        _draw_dashed_line(odraw, ax0, sy_clip, ax1, sy_clip, fill=(139, 148, 158, 180), width=2, dash=6, gap=6)

    draw_milestones(ax0, ay0, ax1, ay1, show_labels=False)

    gn_raw_pts = [
        (map_x(s, ax0, ax1), map_y(math.log10(max(0.15, g)), log_min, log_max, ay0, ay1))
        for s, g in zip(data.steps, data.grad_norms) if math.isfinite(g)
    ]
    _draw_polyline(odraw, gn_raw_pts, fill=(248, 81, 73, 70), width=1)

    gn_med_pts = [
        (map_x(s, ax0, ax1), map_y(math.log10(max(0.15, g)), log_min, log_max, ay0, ay1))
        for s, g in zip(data.steps, gn_med) if math.isfinite(g)
    ]
    _draw_polyline(draw, gn_med_pts, fill=(255, 198, 109, 255), width=3)

    # Stats box in bottom-right or top-right inside Panel 3
    stats_lines = [
        f"p50={gn_p50:.2f}  p90={gn_p90:.2f}  p99={gn_p99:.2f}",
        f"max={gn_max:.1f}  >20: {gn_gt20}/{len(finite_gns)}  NaNs: {data.nan_count}",
    ]
    box_w, box_h = 330, 48
    bx = ax1 - box_w - 12
    by = ay0 + 10
    odraw.rounded_rectangle([bx, by, bx + box_w, by + box_h], radius=6, fill=(13, 17, 23, 210), outline=border_col, width=1)
    odraw.text((bx + 10, by + 6), stats_lines[0], font=f_small, fill=text_primary)
    odraw.text((bx + 10, by + 26), stats_lines[1], font=f_small, fill=text_muted)

    draw_legend(p3x, p3y, [
        ("Raw grad_norm", (248, 81, 73, 200)),
        ("Rolling median", (255, 198, 109, 255)),
        (f"clip={gclip:g}", (139, 148, 158, 220)),
    ])

    # ---------------- Panel 4: Throughput (Tok/s) ----------------
    p4x, p4y = margin_x + panel_w + panel_gap_x, grid_top + panel_h + panel_gap_y
    ax0, ay0, ax1, ay1 = draw_panel_frame(p4x, p4y, "Throughput (Tokens / sec)")

    pos_tps = [t for t in data.tps if t > 0 and math.isfinite(t)]
    tps_max = max(pos_tps, default=10000.0) * 1.08
    tps_min = 0.0
    for yt in nice_ticks(tps_min, tps_max, 5):
        sy = map_y(yt, tps_min, tps_max, ay0, ay1)
        draw.line([(ax0, sy), (ax1, sy)], fill=grid_col, width=1)
        lbl = f"{yt / 1000:.0f}k" if yt >= 1000 else f"{yt:.0f}"
        lw, _ = _text_size(draw, lbl, f_axis)
        draw.text((ax0 - lw - 8, sy - 8), lbl, font=f_axis, fill=text_muted)

    draw_milestones(ax0, ay0, ax1, ay1, show_labels=False)

    tps_raw_pts = [
        (map_x(s, ax0, ax1), map_y(t, tps_min, tps_max, ay0, ay1))
        for s, t in zip(data.steps, data.tps) if math.isfinite(t)
    ]
    _draw_polyline(odraw, tps_raw_pts, fill=(46, 160, 67, 60), width=1)

    tps_ema_pts = [
        (map_x(s, ax0, ax1), map_y(t, tps_min, tps_max, ay0, ay1))
        for s, t in zip(data.steps, tps_ema) if math.isfinite(t)
    ]
    _draw_polyline(draw, tps_ema_pts, fill=(57, 211, 83, 255), width=3)

    # Stage 1 / Stage 2 averages if growth occurred
    growth_ms = [m for m in data.milestones if m.kind == "growth"]
    legend_p4 = [("Raw Tok/s", (46, 160, 67, 200)), (f"EMA({smooth_window})", (57, 211, 83, 255))]
    if growth_ms:
        gstep = growth_ms[0].step
        s1_tps = [t for s, t in zip(data.steps, data.tps) if s < gstep and t > 1000]
        s2_tps = [t for s, t in zip(data.steps, data.tps) if s > gstep and t > 1000]
        if s1_tps and s2_tps:
            s1_avg = sum(s1_tps) / len(s1_tps)
            s2_avg = sum(s2_tps) / len(s2_tps)
            info_txt = f"Stage-1 avg: {s1_avg:,.0f} Tok/s  |  Stage-2 avg: {s2_avg:,.0f} Tok/s"
            tw, _ = _text_size(draw, info_txt, f_small)
            odraw.rounded_rectangle([ax1 - tw - 26, ay0 + 10, ax1 - 10, ay0 + 36], radius=6, fill=(13, 17, 23, 210), outline=border_col, width=1)
            odraw.text((ax1 - tw - 18, ay0 + 15), info_txt, font=f_small, fill=text_primary)

    draw_legend(p4x, p4y, legend_p4)

    # Composite overlay and save atomically
    out_img = Image.alpha_composite(img, overlay).convert("RGB")
    tmp_path = out_path.with_suffix(".png.tmp")
    out_img.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)


# ---------------------------------------------------------------------------
# Offline interactive HTML dashboard
# ---------------------------------------------------------------------------


def _downsample_minmax(
    steps: list[int],
    losses: list[float],
    lr_scales: list[float],
    tps: list[float],
    grad_norms: list[float],
    max_buckets: int = 1200,
) -> list[list[float]]:
    """Bucket downsample keeping min/max loss & max grad_norm per bucket so spikes remain visible."""
    n = len(steps)
    if n <= max_buckets:
        return [
            [steps[i], round(losses[i], 4), round(lr_scales[i], 4), round(tps[i], 1), round(grad_norms[i], 3)]
            for i in range(n)
        ]

    bucket_size = n / max_buckets
    picked: set[int] = set()
    for b in range(max_buckets):
        lo = int(b * bucket_size)
        hi = min(n, int((b + 1) * bucket_size))
        if lo >= hi:
            continue
        picked.add(lo)
        # Preserve min/max loss and max grad_norm in bucket
        max_gn_i = max(range(lo, hi), key=lambda k: grad_norms[k] if math.isfinite(grad_norms[k]) else -1.0)
        min_l_i = min(range(lo, hi), key=lambda k: losses[k] if math.isfinite(losses[k]) else 1e9)
        max_l_i = max(range(lo, hi), key=lambda k: losses[k] if math.isfinite(losses[k]) else -1e9)
        picked.update((max_gn_i, min_l_i, max_l_i))
    picked.add(n - 1)

    return [
        [steps[i], round(losses[i], 4), round(lr_scales[i], 4), round(tps[i], 1), round(grad_norms[i], 3)]
        for i in sorted(picked)
    ]


def render_html(data: RunData, out_path: Path, smooth_window: int = 40) -> None:
    cur_step = data.steps[-1] if data.steps else 0
    max_steps = int(data.config.get("max_steps", 0) or 0)
    pct = (100.0 * cur_step / max_steps) if max_steps > 0 else 0.0
    recent_tps = [t for t in data.tps[-100:] if t > 0]
    avg_tps = (sum(recent_tps) / len(recent_tps)) if recent_tps else 0.0

    finite_gns = sorted(g for g in data.grad_norms if math.isfinite(g) and g > 0)
    gn_p50 = percentile(finite_gns, 0.50)
    gn_max = finite_gns[-1] if finite_gns else 0.0

    payload = {
        "run_name": data.run_dir.name,
        "variant": data.config.get("model_variant", ""),
        "scale": data.config.get("scale", ""),
        "cur_step": cur_step,
        "max_steps": max_steps,
        "pct": round(pct, 2),
        "elapsed": fmt_duration(data.elapsed_seconds),
        "eta": fmt_duration(data.eta_seconds),
        "tokens": fmt_tokens(data.tokens_seen),
        "last_log": data.last_log_time_str or "-",
        "primary_bpt": data.primary_bpt,
        "logged_bpt": round(data.logged_bpt, 4) if data.logged_bpt else None,
        "bpt_mismatch": data.bpt_mismatch,
        "grad_clip": float(data.config.get("grad_clip", 1.0) or 1.0),
        "gn_p50": round(gn_p50, 3),
        "gn_max": round(gn_max, 2),
        "nan_count": data.nan_count,
        "avg_tps": round(avg_tps, 1),
        "default_smooth": smooth_window,
        "train": _downsample_minmax(
            data.steps, data.losses, data.lr_scales, data.tps, data.grad_norms
        ),
        "evals": [
            [
                s,
                round(vl, 4),
                round(vb, 4),
                round(vt, 4),
            ]
            for s, vl, vb, vt in zip(
                data.eval_steps,
                data.eval_losses,
                data.eval_bpbs,
                data.eval_bpbs_true if data.eval_bpbs_true else data.eval_bpbs,
            )
        ],
        "milestones": [
            {"step": m.step, "label": m.label, "kind": m.kind, "detail": m.detail}
            for m in data.milestones
        ],
    }

    growth_step = next((m.step for m in data.milestones if m.kind == "growth"), 0)
    cool_step = next((m.step for m in data.milestones if m.kind == "cooldown"), 0)

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<title>Minotaur Dashboard — {data.run_dir.name}</title>
<style>
  :root {{
    --bg: #0d1117; --card: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
  h1 {{ margin: 0; font-size: 22px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  button, label.ctrl {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 13px; cursor: pointer;
  }}
  button.active {{ border-color: var(--accent); color: var(--accent); }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px;
  }}
  .kpi .lbl {{ color: var(--muted); font-size: 12px; }}
  .kpi .val {{ font-family: ui-monospace, monospace; font-size: 18px; font-weight: 600; margin-top: 4px; }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 16px;
  }}
  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 14px; position: relative;
  }}
  .panel-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .panel-title {{ font-weight: 600; font-size: 15px; }}
  .panel-sub {{ color: var(--muted); font-size: 12px; }}
  canvas {{ width: 100%; height: 320px; display: block; cursor: crosshair; }}
  #tooltip {{
    position: fixed; pointer-events: none; display: none; z-index: 99;
    background: rgba(13, 17, 23, 0.94); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12px;
    font-family: ui-monospace, monospace; color: var(--text); line-height: 1.45;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title">Minotaur Training Dashboard</h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div class="controls">
    <button class="zoom-btn active" data-min="0">All</button>
    <button class="zoom-btn" data-min="{growth_step}">Stage 2 ({growth_step // 1000}k+)</button>
    <button class="zoom-btn" data-min="{max(0, cur_step - 20000)}">Letzte 20k</button>
    <button class="zoom-btn" data-min="{max(0, cool_step - 5000)}">Cooldown</button>
    <label class="ctrl">Smooth: <input id="smooth" type="range" min="1" max="120" value="{smooth_window}"> <span id="smoothVal">{smooth_window}</span></label>
    <label class="ctrl"><input id="logGn" type="checkbox" checked> Log10 GradNorm</label>
    <label class="ctrl"><input id="autoReload" type="checkbox"> Auto-Reload (60s)</label>
  </div>
</header>

<div class="kpis" id="kpis"></div>

<div class="grid">
  <div class="panel">
    <div class="panel-head"><span class="panel-title">Loss (Train & Val)</span><span class="panel-sub" id="subLoss"></span></div>
    <canvas id="cLoss"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head"><span class="panel-title">Validation BPB & WSD LR Scale</span><span class="panel-sub" id="subBpb"></span></div>
    <canvas id="cBpb"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head"><span class="panel-title">Gradient Norm</span><span class="panel-sub" id="subGn"></span></div>
    <canvas id="cGn"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head"><span class="panel-title">Throughput (Tok/s)</span><span class="panel-sub" id="subTps"></span></div>
    <canvas id="cTps"></canvas>
  </div>
</div>

<div id="tooltip"></div>

<script>
const DATA = {json.dumps(payload)};

let minStepFilter = 0;
let smoothWin = DATA.default_smooth || 40;
let useLogGn = true;
let hoverStep = null;

function ema(arr, w) {{
  const a = 2 / (Math.max(1, w) + 1);
  let acc = null;
  return arr.map(v => {{
    if (!Number.isFinite(v)) return acc ?? 0;
    acc = acc === null ? v : a * v + (1 - a) * acc;
    return acc;
  }});
}}

function renderHeader() {{
  document.getElementById('title').textContent = `Minotaur — ${{DATA.run_name}}`;
  document.getElementById('subtitle').textContent =
    `${{DATA.variant}} | ${{DATA.scale}} | elapsed ${{DATA.elapsed}} | ETA ${{DATA.eta}} | last log ${{DATA.last_log}}`;
  const lastEval = DATA.evals[DATA.evals.length - 1];
  const lastTrain = DATA.train[DATA.train.length - 1];
  const bpbStr = lastEval
    ? (DATA.bpt_mismatch ? `${{lastEval[2].toFixed(4)}} (EN: ${{lastEval[3].toFixed(4)}})` : `${{lastEval[2].toFixed(4)}}`)
    : '-';
  const cards = [
    ['Step / Progress', `${{DATA.cur_step.toLocaleString()}} / ${{DATA.max_steps.toLocaleString()}} (${{DATA.pct}}%)`, '#58a6ff'],
    ['Tokens Seen', DATA.tokens, '#79c0ff'],
    ['Latest Val Loss', lastEval ? `${{lastEval[1].toFixed(4)}} (@${{Math.round(lastEval[0]/1000)}}k)` : '-', '#ffa657'],
    ['Val BPB (logged / true)', bpbStr, '#bc8cff'],
    ['LR Scale', lastTrain ? lastTrain[2].toFixed(4) : '-', '#f2cc60'],
    ['Grad Norm (p50 / max)', `${{DATA.gn_p50}} / ${{DATA.gn_max}} (NaN: ${{DATA.nan_count}})`, '#ff7b72'],
    ['Recent Throughput', `${{DATA.avg_tps.toLocaleString()}} Tok/s`, '#3fb950'],
  ];
  document.getElementById('kpis').innerHTML = cards.map(c =>
    `<div class="kpi"><div class="lbl">${{c[0]}}</div><div class="val" style="color:${{c[2]}}">${{c[1]}}</div></div>`
  ).join('');
  if (DATA.bpt_mismatch) {{
    document.getElementById('subBpb').textContent = `true EN bpt=${{DATA.primary_bpt}} vs mix=${{DATA.logged_bpt}}`;
  }}
  document.getElementById('subGn').textContent = `clip=${{DATA.grad_clip}}, p50=${{DATA.gn_p50}}, max=${{DATA.gn_max}}`;
}}

function setupCanvas(canvas) {{
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {{ ctx, w: rect.width, h: rect.height }};
}}

function drawChart(canvasId, opts) {{
  const canvas = document.getElementById(canvasId);
  const {{ ctx, w, h }} = setupCanvas(canvas);
  const padL = 56, padR = opts.rightAxis ? 52 : 16, padT = 16, padB = 28;
  const pw = w - padL - padR, ph = h - padT - padB;
  ctx.clearRect(0, 0, w, h);

  const xMin = opts.xMin, xMax = Math.max(opts.xMin + 1, opts.xMax);
  const yMin = opts.yMin, yMax = Math.max(opts.yMin + 1e-6, opts.yMax);
  const mx = s => padL + (s - xMin) / (xMax - xMin) * pw;
  const my = v => padT + ph - (Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin) * ph;

  // Grid
  ctx.strokeStyle = '#262c36'; ctx.lineWidth = 1; ctx.fillStyle = '#8b949e'; ctx.font = '11px ui-monospace, monospace';
  for (let i = 0; i <= 4; i++) {{
    const yv = yMin + (yMax - yMin) * i / 4;
    const py = my(yv);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
    const lbl = opts.yFmt ? opts.yFmt(yv) : yv.toFixed(2);
    ctx.textAlign = 'right'; ctx.fillText(lbl, padL - 6, py + 4);
  }}
  for (let i = 0; i <= 5; i++) {{
    const xv = xMin + (xMax - xMin) * i / 5;
    const px = mx(xv);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(xv >= 1000 ? `${{Math.round(xv/1000)}}k` : Math.round(xv), px, padT + ph + 16);
  }}

  // Milestones
  for (const ms of DATA.milestones) {{
    if (ms.step < xMin || ms.step > xMax) continue;
    const px = mx(ms.step);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = ms.kind === 'growth' ? '#d2a8ff' : (ms.kind === 'cooldown' ? '#f2cc60' : '#8b949e');
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle; ctx.textAlign = 'left';
    ctx.fillText(ms.label, Math.min(px + 4, padL + pw - 80), padT + 12);
    ctx.restore();
  }}

  // Series
  for (const s of opts.series) {{
    if (!s.pts.length) continue;
    ctx.save();
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2;
    ctx.beginPath();
    s.pts.forEach((p, idx) => {{
      const px = mx(p[0]);
      const py = s.right ? (padT + ph - p[1] / 1.05 * ph) : my(p[1]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }});
    ctx.stroke();
    ctx.restore();
  }}

  // Hover crosshair
  if (hoverStep !== null && hoverStep >= xMin && hoverStep <= xMax) {{
    const hx = mx(hoverStep);
    ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + ph); ctx.stroke();
  }}

  canvas._meta = {{ padL, pw, xMin, xMax }};
}}

function renderAll() {{
  const tr = DATA.train.filter(r => r[0] >= minStepFilter);
  const ev = DATA.evals.filter(r => r[0] >= minStepFilter);
  if (!tr.length) return;
  const xMin = tr[0][0], xMax = tr[tr.length - 1][0];
  const lossEma = ema(tr.map(r => r[1]), Math.max(1, Math.round(smoothWin / 4)));
  const tpsEma = ema(tr.map(r => r[3]), Math.max(1, Math.round(smoothWin / 4)));
  const gnEma = ema(tr.map(r => r[4]), Math.max(1, Math.round(smoothWin / 4)));

  const yLossMin = Math.min(...lossEma, ...(ev.length ? ev.map(e => e[1]) : [10])) - 0.12;
  const yLossMax = Math.min(Math.max(...tr.map(r => r[1])), Math.max((ev[0]?.[1] ?? 7.5) + 0.4, 7.8));
  drawChart('cLoss', {{
    xMin, xMax, yMin: yLossMin, yMax: yLossMax,
    series: [
      {{ pts: tr.map(r => [r[0], r[1]]), color: 'rgba(56,139,253,0.28)', width: 1 }},
      {{ pts: tr.map((r, i) => [r[0], lossEma[i]]), color: '#58d2ff', width: 2.2 }},
      {{ pts: ev.map(e => [e[0], e[1]]), color: '#ffa657', width: 2.5 }},
    ]
  }});

  const allBpb = ev.flatMap(e => DATA.bpt_mismatch ? [e[2], e[3]] : [e[2]]);
  const bMin = allBpb.length ? Math.min(...allBpb) - 0.05 : 1.0;
  const bMax = allBpb.length ? Math.min(Math.max(...allBpb) + 0.06, 2.6) : 2.5;
  const bpbSeries = [
    {{ pts: tr.map(r => [r[0], r[2]]), color: 'rgba(242,204,96,0.75)', width: 1.8, right: true }},
    {{ pts: ev.map(e => [e[0], e[2]]), color: '#bc8cff', width: 2.5 }},
  ];
  if (DATA.bpt_mismatch) bpbSeries.push({{ pts: ev.map(e => [e[0], e[3]]), color: '#3fb950', width: 2.5 }});
  drawChart('cBpb', {{ xMin, xMax, yMin: bMin, yMax: bMax, rightAxis: true, series: bpbSeries }});

  const gnVal = g => useLogGn ? Math.log10(Math.max(0.15, g)) : g;
  const gnMax = Math.max(...tr.map(r => r[4]), 5);
  drawChart('cGn', {{
    xMin, xMax,
    yMin: useLogGn ? Math.log10(0.15) : 0,
    yMax: useLogGn ? Math.log10(gnMax * 1.3) : Math.min(gnMax, 25),
    yFmt: v => useLogGn ? Math.pow(10, v).toFixed(1) : v.toFixed(1),
    series: [
      {{ pts: tr.map(r => [r[0], gnVal(r[4])]), color: 'rgba(248,81,73,0.35)', width: 1 }},
      {{ pts: tr.map((r, i) => [r[0], gnVal(gnEma[i])]), color: '#ffc66d', width: 2.2 }},
    ]
  }});

  const tpsMax = Math.max(...tr.map(r => r[3]), 1000) * 1.08;
  drawChart('cTps', {{
    xMin, xMax, yMin: 0, yMax: tpsMax,
    yFmt: v => v >= 1000 ? `${{(v/1000).toFixed(0)}}k` : v.toFixed(0),
    series: [
      {{ pts: tr.map(r => [r[0], r[3]]), color: 'rgba(46,160,67,0.3)', width: 1 }},
      {{ pts: tr.map((r, i) => [r[0], tpsEma[i]]), color: '#39d353', width: 2.2 }},
    ]
  }});
}}

const tip = document.getElementById('tooltip');
document.querySelectorAll('canvas').forEach(c => {{
  c.addEventListener('mousemove', ev => {{
    if (!c._meta) return;
    const rect = c.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const {{ padL, pw, xMin, xMax }} = c._meta;
    const frac = Math.min(1, Math.max(0, (x - padL) / pw));
    hoverStep = Math.round(xMin + frac * (xMax - xMin));
    // Find nearest train & eval
    let bestT = DATA.train[0];
    for (const r of DATA.train) if (Math.abs(r[0] - hoverStep) < Math.abs(bestT[0] - hoverStep)) bestT = r;
    let bestE = DATA.evals[0];
    for (const e of DATA.evals) if (Math.abs(e[0] - hoverStep) < Math.abs(bestE[0] - hoverStep)) bestE = e;
    tip.style.display = 'block';
    tip.style.left = (ev.clientX + 14) + 'px';
    tip.style.top = (ev.clientY + 14) + 'px';
    tip.innerHTML = `<b>step ~${{bestT[0].toLocaleString()}}</b><br>` +
      `loss: ${{bestT[1]}} | lr: ${{bestT[2]}}<br>` +
      `gn: ${{bestT[4]}} | tps: ${{bestT[3]}}<br>` +
      (bestE ? `eval(@${{bestE[0]}}): loss=${{bestE[1]}}, bpb=${{bestE[2]}}` + (DATA.bpt_mismatch ? ` (EN ${{bestE[3]}})` : '') : '');
    renderAll();
  }});
  c.addEventListener('mouseleave', () => {{ hoverStep = null; tip.style.display = 'none'; renderAll(); }});
}});

document.querySelectorAll('.zoom-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.zoom-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    minStepFilter = parseInt(btn.dataset.min || '0', 10);
    renderAll();
  }});
}});
document.getElementById('smooth').addEventListener('input', e => {{
  smoothWin = parseInt(e.target.value, 10);
  document.getElementById('smoothVal').textContent = smoothWin;
  renderAll();
}});
document.getElementById('logGn').addEventListener('change', e => {{
  useLogGn = e.target.checked; renderAll();
}});
let reloadTimer = null;
document.getElementById('autoReload').addEventListener('change', e => {{
  if (reloadTimer) clearInterval(reloadTimer);
  if (e.target.checked) reloadTimer = setInterval(() => location.reload(), 60000);
}});

window.addEventListener('resize', renderAll);
renderHeader();
renderAll();
</script>
</body>
</html>
"""
    tmp_path = out_path.with_suffix(".html.tmp")
    tmp_path.write_text(html, encoding="utf-8")
    os.replace(tmp_path, out_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only plot & dashboard generator for Minotaur runs")
    parser.add_argument("run_dir", nargs="?", type=Path, help="Path to a run directory")
    parser.add_argument("--latest", action="store_true", help="Auto-select most recently updated run")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to run_dir)")
    parser.add_argument("--smooth-window", type=int, default=40, help="EMA smoothing window in log points")
    parser.add_argument("--watch", type=int, default=0, help="Refresh interval in seconds (0 = run once)")
    parser.add_argument("--no-png", action="store_true", help="Skip PNG generation")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML dashboard generation")
    args = parser.parse_args()

    run_dir = find_latest_run() if (args.latest or args.run_dir is None) else args.run_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_once() -> None:
        data = parse_run(run_dir)
        ts = datetime.now().strftime("%H:%M:%S")
        outputs: list[str] = []
        if not args.no_png:
            png_path = out_dir / "training_curves.png"
            render_png(data, png_path, smooth_window=args.smooth_window)
            outputs.append(str(png_path))
        if not args.no_html:
            html_path = out_dir / "dashboard.html"
            render_html(data, html_path, smooth_window=args.smooth_window)
            outputs.append(str(html_path))
        cur_step = data.steps[-1] if data.steps else 0
        print(f"[{ts}] Rendered {len(data.steps)} train / {len(data.eval_steps)} eval pts (step={cur_step}) -> {', '.join(outputs)}")

    run_once()
    if args.watch and args.watch > 0:
        try:
            while True:
                time.sleep(args.watch)
                run_once()
        except KeyboardInterrupt:
            print("\nStopped watch mode.")


if __name__ == "__main__":
    main()
