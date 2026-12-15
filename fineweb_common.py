from __future__ import annotations

import fcntl
import html
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW, Muon


class FineWebMemmapBatcher:
    """Schneller, deterministischer Memmap-Batcher für gecachte FineWeb-Edu Tokens (uint32)."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        batch_size: int,
        max_tokens: int,
        seed: int = 42,
        shuffle: bool = True,
        dtype_name: str = "uint32",
    ):
        np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32
        self.data = np.memmap(bin_path, dtype=np_dtype, mode="r")
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)

        usable_tokens = min(int(max_tokens), len(self.data) - 1)
        self.n_chunks = usable_tokens // self.seq_len
        self.n_batches = self.n_chunks // self.batch_size
        self.effective_chunks = self.n_batches * self.batch_size
        self.total_tokens = self.effective_chunks * self.seq_len

        order = np.arange(self.n_chunks, dtype=np.int64)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)
        self.order = order[: self.effective_chunks].reshape(self.n_batches, self.batch_size)
        self._offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]

    def __len__(self) -> int:
        return self.n_batches

    def get_batch(self, step_idx: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_ids = self.order[step_idx]
        starts = (chunk_ids * self.seq_len)[:, None]
        tokens = np.asarray(self.data[starts + self._offsets], dtype=np.int64)
        t = torch.from_numpy(tokens)
        x = t[:, :-1]
        y = t[:, 1:]
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def get_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_ratio

    decay_ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_ratio + coeff * (1.0 - min_ratio)


def build_optimizers(model: nn.Module, cfg) -> tuple[Muon, AdamW]:
    muon_params = []
    adamw_params = []
    for name, param in model.named_parameters():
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

    muon_opt = Muon(muon_params, lr=cfg.muon_lr, momentum=cfg.muon_momentum)
    use_fused = torch.cuda.is_available()
    adamw_opt = AdamW(
        adamw_params,
        lr=cfg.adamw_lr,
        betas=cfg.adamw_betas,
        weight_decay=cfg.weight_decay,
        fused=use_fused,
    )
    return muon_opt, adamw_opt


def _svg_line_chart(
    title: str,
    series: list[dict[str, Any]],
    y_label: str,
    width: int = 620,
    height: int = 250,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 20, 32, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    pts_all = [(p[0], p[1]) for s in series for p in s["points"] if math.isfinite(p[0]) and math.isfinite(p[1])]
    if not pts_all:
        return (
            f'<div class="card"><h3>{html.escape(title)}</h3>'
            f'<div class="empty">Warte auf Messpunkte...</div></div>'
        )

    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 0.1
    else:
        pad_y = 0.06 * (ymax - ymin)
        ymin -= pad_y
        ymax += pad_y

    def sx(x: float) -> float:
        return pad_l + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - ymin) / (ymax - ymin) * ph

    grid_lines = []
    for i in range(5):
        frac = i / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = sy(yv)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" stroke="#263042" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#8b9bb4" font-size="11">{yv:.3g}</text>'
        )
    for i in range(5):
        frac = i / 4.0
        xv = xmin + frac * (xmax - xmin)
        xp = sx(xv)
        grid_lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + ph}" stroke="#1e2736" stroke-dasharray="3,3"/>'
            f'<text x="{xp:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="#8b9bb4" font-size="11">{xv:.1f}M</text>'
        )

    paths = []
    legends = []
    lx = pad_l
    for s in series:
        pts = [(x, y) for x, y in s["points"] if math.isfinite(x) and math.isfinite(y)]
        color = s["color"]
        label = s["label"]
        if pts:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
            paths.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>')
            lx_pt, ly_pt = sx(pts[-1][0]), sy(pts[-1][1])
            paths.append(f'<circle cx="{lx_pt:.1f}" cy="{ly_pt:.1f}" r="3.5" fill="{color}"/>')
        legends.append(
            f'<rect x="{lx}" y="8" width="12" height="3" fill="{color}" rx="1.5"/>'
            f'<text x="{lx + 17}" y="13" fill="#cdd9e5" font-size="11">{html.escape(label)}</text>'
        )
        lx += 18 + len(label) * 6.8 + 16

    svg = (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="display:block;overflow:visible">'
        f'{"".join(grid_lines)}'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#324056"/>'
        f'{"".join(paths)}'
        f'{"".join(legends)}'
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 3}" text-anchor="middle" fill="#7687a1" font-size="11">Tokens (M) — {html.escape(y_label)}</text>'
        f'</svg>'
    )
    return f'<div class="card"><h3>{html.escape(title)}</h3>{svg}</div>'


class ComparisonDashboard:
    """Schreibt strukturierte JSONL-Telemetrie und rendert ein Live-HTML-Dashboard."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.lock_path = self.run_dir / ".metrics.lock"
        self.html_path = self.run_dir / "dashboard.html"

    def reset(self) -> None:
        with open(self.lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            self.metrics_path.write_text("", encoding="utf-8")
            self._render_locked()

    def log(self, record: dict[str, Any]) -> None:
        with open(self.lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self._render_locked()

    def _render_locked(self) -> None:
        records: list[dict[str, Any]] = []
        if self.metrics_path.exists():
            for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        runs: dict[str, dict[str, Any]] = {}
        for rec in records:
            rname = rec.get("run", "unknown")
            st = runs.setdefault(
                rname,
                {
                    "meta": {},
                    "train": [],
                    "eval": [],
                    "status": "pending",
                    "done": {},
                },
            )
            kind = rec.get("kind")
            if kind == "meta":
                st["meta"] = rec
                st["status"] = "running"
            elif kind == "train":
                st["train"].append(rec)
                st["status"] = "running"
            elif kind == "eval":
                st["eval"].append(rec)
            elif kind == "done":
                st["done"] = rec
                st["status"] = "done"

        any_running = any(r["status"] == "running" for r in runs.values())
        refresh_tag = '<meta http-equiv="refresh" content="4">' if any_running else ""

        cards_html = []
        for rname, label, accent in [
            ("stock", "Stock Transformer (Baseline)", "#58a6ff"),
            ("lejepa", "LeJEPA World-Model Transformer", "#3fb950"),
        ]:
            st = runs.get(rname)
            if not st:
                cards_html.append(
                    f'<div class="kpi-card" style="border-top:3px solid {accent}">'
                    f'<div class="kpi-head"><span>{label}</span><span class="badge pending">wartend</span></div>'
                    f'<div class="empty">Noch nicht gestartet.</div></div>'
                )
                continue

            meta = st["meta"]
            tr = st["train"][-1] if st["train"] else {}
            ev = st["eval"][-1] if st["eval"] else {}
            best_ppl = min((e["val_ppl"] for e in st["eval"]), default=None)
            best_ce = min((e["val_ce"] for e in st["eval"]), default=None)

            target_tok = max(1, int(meta.get("target_tokens", 90_000_000)))
            cur_tok = int(st["done"].get("tokens", tr.get("tokens", 0)))
            pct = min(100.0, 100.0 * cur_tok / target_tok)
            tps = tr.get("tok_per_s", st["done"].get("avg_tok_per_s", 0.0))
            eta_s = tr.get("eta_s", 0.0)
            elapsed_s = st["done"].get("elapsed_s", tr.get("elapsed_s", 0.0))
            status = st["status"]

            extra_jepa = ""
            if rname == "lejepa" and tr:
                extra_jepa = (
                    f'<div class="subrow">Pred1: <b>{tr.get("pred1", 0):.3f}</b> '
                    f'({tr.get("gain_pct", 0):+.1f}% vs copy) · Roll2: <b>{tr.get("roll2", 0):.3f}</b> · '
                    f'SIGReg: <b>{tr.get("sigreg", 0):.3f}</b> · Rank: <b>{tr.get("z_rank", 0):.1f}</b> · '
                    f'Gates(wm={tr.get("wm_gate", 0):.2f}, ctx={tr.get("ctx_gate", 0):.2f})</div>'
                )

            cards_html.append(
                f'<div class="kpi-card" style="border-top:3px solid {accent}">'
                f'  <div class="kpi-head">'
                f'    <span>{label} <small>({meta.get("params", 0):,} Params)</small></span>'
                f'    <span class="badge {status}">{status.upper()}</span>'
                f'  </div>'
                f'  <div class="progress-wrap"><div class="progress-bar" style="width:{pct:.1f}%;background:{accent}"></div></div>'
                f'  <div class="subrow">{cur_tok/1e6:.2f}M / {target_tok/1e6:.1f}M Tokens ({pct:.1f}%) · '
                f'Step {tr.get("step", st["done"].get("steps", 0))}/{meta.get("total_steps", "?")} · '
                f'{tps:,.0f} tok/s · Laufzeit {elapsed_s/60:.1f}m'
                f'{f" · ETA {eta_s/60:.1f}m" if status == "running" else ""}</div>'
                f'  <div class="metrics-grid">'
                f'    <div><span>Train CE</span><strong>{tr.get("train_ce", float("nan")):.4f}</strong></div>'
                f'    <div><span>Letzte Val CE</span><strong>{ev.get("val_ce", float("nan")):.4f}</strong></div>'
                f'    <div><span>Letzte Val PPL</span><strong>{ev.get("val_ppl", float("nan")):.2f}</strong></div>'
                f'    <div><span>Beste Val PPL</span><strong>{best_ppl:.2f}</strong></div>'
                f'    <div><span>Beste Val CE</span><strong>{best_ce:.4f}</strong></div>'
                f'  </div>'
                f'  {extra_jepa}'
                f'</div>'
            ) if (best_ppl is not None and best_ce is not None) else cards_html.append(
                f'<div class="kpi-card" style="border-top:3px solid {accent}">'
                f'  <div class="kpi-head"><span>{label} <small>({meta.get("params", 0):,} Params)</small></span>'
                f'  <span class="badge {status}">{status.upper()}</span></div>'
                f'  <div class="progress-wrap"><div class="progress-bar" style="width:{pct:.1f}%;background:{accent}"></div></div>'
                f'  <div class="subrow">{cur_tok/1e6:.2f}M / {target_tok/1e6:.1f}M Tokens ({pct:.1f}%) · {tps:,.0f} tok/s</div>'
                f'  <div class="metrics-grid">'
                f'    <div><span>Train CE</span><strong>{tr.get("train_ce", float("nan")):.4f}</strong></div>'
                f'    <div><span>Val CE</span><strong>—</strong></div>'
                f'    <div><span>Val PPL</span><strong>—</strong></div>'
                f'  </div>{extra_jepa}</div>'
            )

        def _curve_pts(
            rname: str, series_key: str, val_key: str, trim_above: float | None = None
        ) -> list[tuple[float, float]]:
            pts = [
                (r["tokens"] / 1e6, r[val_key])
                for r in runs.get(rname, {}).get(series_key, [])
                if r.get("step", 1) > 0 and val_key in r
            ]
            if trim_above is not None and any(y <= trim_above for _, y in pts):
                pts = [(x, y) for x, y in pts if y <= trim_above]
            if not pts:
                pts = [
                    (r["tokens"] / 1e6, r[val_key])
                    for r in runs.get(rname, {}).get(series_key, [])
                    if val_key in r
                ]
            return pts

        stock_tr = _curve_pts("stock", "train", "train_ce", trim_above=15.0)
        jepa_tr = _curve_pts("lejepa", "train", "train_ce", trim_above=15.0)
        stock_vce = _curve_pts("stock", "eval", "val_ce", trim_above=15.0)
        jepa_vce = _curve_pts("lejepa", "eval", "val_ce", trim_above=15.0)
        stock_ppl = _curve_pts("stock", "eval", "val_ppl", trim_above=5000.0)
        jepa_ppl = _curve_pts("lejepa", "eval", "val_ppl", trim_above=5000.0)

        jepa_recs = runs.get("lejepa", {}).get("train", [])
        jepa_pred1 = [(r["tokens"] / 1e6, r["pred1"]) for r in jepa_recs if "pred1" in r]
        jepa_copy = [(r["tokens"] / 1e6, r["copy_base"]) for r in jepa_recs if "copy_base" in r]
        jepa_roll2 = [(r["tokens"] / 1e6, r["roll2"]) for r in jepa_recs if "roll2" in r]
        jepa_sig = [(r["tokens"] / 1e6, r["sigreg"]) for r in jepa_recs if "sigreg" in r]

        charts_html = "".join(
            [
                _svg_line_chart(
                    "Train CE Loss (niedriger = besser)",
                    [
                        {"label": "Stock", "color": "#58a6ff", "points": stock_tr},
                        {"label": "LeJEPA", "color": "#3fb950", "points": jepa_tr},
                    ],
                    "CE Loss",
                ),
                _svg_line_chart(
                    "Validation CE Loss (niedriger = besser)",
                    [
                        {"label": "Stock", "color": "#58a6ff", "points": stock_vce},
                        {"label": "LeJEPA", "color": "#3fb950", "points": jepa_vce},
                    ],
                    "Val CE",
                ),
                _svg_line_chart(
                    "Validation Perplexity (niedriger = besser)",
                    [
                        {"label": "Stock", "color": "#58a6ff", "points": stock_ppl},
                        {"label": "LeJEPA", "color": "#3fb950", "points": jepa_ppl},
                    ],
                    "Val PPL",
                ),
                _svg_line_chart(
                    "LeJEPA World-Model Verluste",
                    [
                        {"label": "Pred1", "color": "#3fb950", "points": jepa_pred1},
                        {"label": "Roll2", "color": "#d2a8ff", "points": jepa_roll2},
                        {"label": "Copy-Base", "color": "#8b9bb4", "points": jepa_copy},
                        {"label": "SIGReg", "color": "#f0883e", "points": jepa_sig},
                    ],
                    "Latent Loss",
                ),
            ]
        )

        # Eval-Vergleichstabelle nach Tokens
        by_tok: dict[int, dict[str, dict[str, Any]]] = {}
        for rname in ("stock", "lejepa"):
            for e in runs.get(rname, {}).get("eval", []):
                by_tok.setdefault(int(e["tokens"]), {})[rname] = e
        rows_html = []
        for tok in sorted(by_tok.keys(), reverse=True)[:15]:
            s_e = by_tok[tok].get("stock")
            j_e = by_tok[tok].get("lejepa")
            s_ce = f"{s_e['val_ce']:.4f} ({s_e['val_ppl']:.2f})" if s_e else "—"
            j_ce = f"{j_e['val_ce']:.4f} ({j_e['val_ppl']:.2f})" if j_e else "—"
            delta = ""
            if s_e and j_e:
                dp = j_e["val_ppl"] - s_e["val_ppl"]
                cls = "good" if dp < 0 else "bad"
                delta = f'<span class="{cls}">{dp:+.2f} PPL</span>'
            rows_html.append(
                f"<tr><td>{tok/1e6:.2f}M</td><td>{s_ce}</td><td>{j_ce}</td><td>{delta}</td></tr>"
            )

        doc = f"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
{refresh_tag}
<title>FineWeb-Edu 90M Vergleich — Stock vs. LeJEPA</title>
<style>
  body {{ margin:0; padding:24px; background:#0d1117; color:#e6edf3; font-family:Inter,system-ui,-apple-system,sans-serif; }}
  h1 {{ margin:0 0 6px 0; font-size:22px; }}
  .subtitle {{ color:#8b9bb4; font-size:13px; margin-bottom:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:16px; margin-bottom:18px; }}
  .kpi-card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }}
  .kpi-head {{ display:flex; justify-content:space-between; align-items:center; font-weight:600; margin-bottom:10px; }}
  .kpi-head small {{ color:#8b9bb4; font-weight:400; }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:999px; font-weight:700; }}
  .badge.running {{ background:#1f6feb33; color:#58a6ff; border:1px solid #388bfd66; }}
  .badge.done {{ background:#23863633; color:#3fb950; border:1px solid #2ea04366; }}
  .badge.pending {{ background:#30363d; color:#8b9bb4; }}
  .progress-wrap {{ height:7px; background:#21262d; border-radius:999px; overflow:hidden; margin-bottom:8px; }}
  .progress-bar {{ height:100%; transition:width .3s; }}
  .subrow {{ font-size:12px; color:#9fb1c9; margin-bottom:10px; font-variant-numeric:tabular-nums; }}
  .metrics-grid {{ display:grid; grid-template-columns:repeat(5,1fr); gap:8px; background:#0d1117; padding:10px; border-radius:8px; margin-bottom:8px; }}
  .metrics-grid div span {{ display:block; font-size:11px; color:#8b9bb4; }}
  .metrics-grid div strong {{ font-size:15px; font-variant-numeric:tabular-nums; }}
  .chart-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:16px; margin-bottom:18px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; }}
  .card h3 {{ margin:0 0 8px 0; font-size:14px; color:#cdd9e5; }}
  .empty {{ color:#6e7681; font-size:13px; padding:24px 0; text-align:center; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #21262d; }}
  th {{ color:#8b9bb4; font-weight:600; }}
  .good {{ color:#3fb950; font-weight:600; }}
  .bad {{ color:#f85149; font-weight:600; }}
</style>
</head>
<body>
  <h1>FineWeb-Edu 90M Benchmark: Stock Transformer vs. LeJEPA World-Model</h1>
  <div class="subtitle">Identische Token-Reihenfolge (Seed 42), BF16 AMP, Muon+AdamW Cosine-Schedule, seq_len=64, batch_size=256 (16,384 tok/step)</div>
  <div class="kpi-grid">{"".join(cards_html)}</div>
  <div class="chart-grid">{charts_html}</div>
  <div class="card">
    <h3>Validation Checkpoints (Val CE / Val PPL)</h3>
    <table>
      <thead><tr><th>Tokens</th><th>Stock Transformer</th><th>LeJEPA World-Model</th><th>Delta (LeJEPA - Stock)</th></tr></thead>
      <tbody>{"".join(rows_html) if rows_html else '<tr><td colspan="4" class="empty">Noch keine Validation-Checkpoints.</td></tr>'}</tbody>
    </table>
  </div>
</body>
</html>"""
        tmp = self.html_path.with_suffix(".html.tmp")
        tmp.write_text(doc, encoding="utf-8")
        os.replace(tmp, self.html_path)
