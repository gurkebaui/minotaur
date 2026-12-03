# Minotaur Reset Plan (`R0` – `R4`)

**Status:** Festgezurrt nach dem Red-Team-Audit ([MINOTAUR_RED_TEAM_REVIEW.md](file:///home/henry/Documents/Henry/minotaur/minotaur_models/MINOTAUR_RED_TEAM_REVIEW.md)).  
**Hardware-Target:** `1× NVIDIA RTX 4060 Ti 16 GB (sm_89)` (skalierbar auf `H100 sm_90`).

---

## 1. Gestrichene & verschobene Komponenten (Zero Kitchen-Sink)

- **Gestrichen für `proxy_150m` / `mid_500m`:**
  - `mHC` (4 Streams + Sinkhorn), `Gated DeltaNet`, `QK-Clip` (redundant zu `QK-Norm` & inkompatibel mit FA-2), `NorMuon`, `Value Residual`
  - `LOMO` auf `proxy_150m` / `mid_500m` (spart bei `ga > 1` 0 MB und bricht Global-Norm-Clipping; bleibt nur optional für `target_3b` mit `ga=1`)
  - `Self-Growth` auf `proxy_150m` / `mid_500m` (State-Reset, tote Kopien, angreifbare Iso-FLOP-Baselines; bleibt opt-in via `--self-growth`)
  - `TDQKR` + `SiLU`-Value-FFN + Multi-Table-Schleife mit Graph-Breaks (stattdessen 1 vektorisierter Gather + L2-Keys + $\tau$)
  - `PleIAs/common_corpus` DE (historisches OCR), `2 Epochen` Wiederholung (stattdessen `1 Epoche × 3B` frische Tokens in `R3`)
  - `49.152`-Vocab (stattdessen kompakter **`32.768`** EN+DE+Code+Math Byte-Level-BPE)
  - Verfrühte `LFM2-700M` / `GPQA` / `τ²-Bench` / `BFCLv4` / `CaseReportBench`-Claims auf `mid_500m`
  - Voreiliges `SDFT`, `Verified Sleep`, `RLVR`, `Conflict-Detection ohne Oracle`, `MQuAKE Multi-Hop Looping` (erst nach stabiler Base!)

---

## 2. Aktive Gates (aktueller `/goal`-Durchlauf: `Prep` → `R2`, ~8 Stunden)

| Gate | Zeitbudget | Inhalt & Ziel | Hartes `GO / NO-GO`-Kriterium |
| :--- | :---: | :--- | :--- |
| **Prep** | `~35–45 min` | 1) Eigener **`32.768` EN+DE+Code+Math BPE** (`tokenizer_minotaur_32k`) + Fertility-Audit (`EN/DE/Code/Math/JSON`, Single-Digit-Splitting).<br>2) Code-Fixes in `minotaur_models/`: `CoLALinear` ohne `F.silu`, `SwiGLU`, ungedrosselte `Conv.in_proj`, `res_scale`-Fix, spektrales `muP`-Muon (`Polar Express` + `CWD=0.1` + FP32-Momentum, kein `max(1.0)`-Clamp), 1-Gather `L2-UltraMemV2`, `ModelEMA`-Fix, `flash_attn_varlen`-Assert, getrennte `EN/DE/Code/Math` Val-BPBs, `uint16` & epochen-permutiertes Sampling.<br>3) `150M`-Token `uint16` Cache + 50-Step Smoke-Test. | Fertility sauber, Single-Digit verified, `flash_attn_varlen` aktiv, 0 NaNs, `< 12.5 GB` Peak VRAM |
| **R0** | `3 × 60 min` | **Iso-Wallclock 3-Wege-Vergleich (`proxy_150m`, `32,768` Tok/Step):**<br>(a) `dense_llama` (Standard Llama-3 SwiGLU + GQA + QK-Norm)<br>(b) `dense_lfm3` (Dense SwiGLU + LFM3 Conv/SWA/MLA)<br>(c) `cola_lfm3` (Lineares CoLA ohne `SiLU` + LFM3) | **`0/16` tote MLPs & Mixer**, max Gewichtsnorm `< 3.5×` Init, 0 NaNs. **Strikter Gewinner nach `val_bpb_mean` bei Iso-Wallclock überlebt.** |
| **R1** | `1–2 × 60 min` | **Iso-Wallclock `UltraMemV2`-Beweis:** `R0_WINNER` **mit vs. ohne** vektorisiertem `L2-UltraMemV2` (`keys_sqrt=256`, `2–4 Tables` in **1 Gather**, `val_lr_mult=8..12`, Key-Dropout in ersten 5 %). | Natürliche Zipf-Utilization (`>40–70 %` über 1M Toks, Top-1k `<30 %`), `key_norm == 1.0`, **UND erstmals klar besserer Val-BPB pro Stunde als ohne UltraMem!** |
| **R2** | `~1.5–2.5 h` | **Früher 50-Step Continual-Learning-Benchmark (`eval_cl_r2.py`)** auf `R1_BEST` (200 neue EN+DE Fakten, 50 Steps × 4 Fakten, Paraphrase-Eval): `Full-FT (AdamW)` vs. `Full-FT (SGD)` vs. `LoRA (r=16)` vs. `UltraMem (Naive)` vs. **`UltraMem-SMFT (TF-IDF + FP32-Delta Zero-WD Sparse SGD + L2-Row-Max-Norm)`**. | `SMFT` erreicht bei vergleichbarer New-Fact-Absorption klar besseres **BWT** und **drastisch geringeren EN/DE/Code/Math Val-BPB-Drift** als `LoRA` & `Full-FT`. |

---

## 3. Zurückgestellte Gates (erst nach Auswertung von `R0`–`R2`)

- **`R3` (`mid_500m` PoC, ~70–85 h resumable):** `3B` frische EN+DE+Code+Math Tokens (`1 Epoche`, `6 GB uint16`) auf dem `R1`-Sieger + komplette Iso-Wallclock & Iso-FLOP Standard-Dense-Baseline + Zero-Shot-Eval (`HellaSwag`, `PIQA`, `ARC-Easy`, `WinoGrande`) + 100-Step CL-Benchmark.
- **`R4` (Run 2 Looping, ~4–6 h):** Erst wenn `R0`–`R3` eine stabile Base liefern – nach Fix von `tbptt_k >= 2`, `MoR+Conv`-Bug in `run2.py` und sauberen Holdout-Multi-Step-Tasks.
