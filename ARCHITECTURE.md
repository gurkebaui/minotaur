# Minotaur-3B: Architektur-Spezifikation (Modell A, Modell B & Run 2)

Dieses Dokument fasst die **finalen, empirisch durch [minotaur_exp](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/logs/master_experiment_report.md) validierten Architekturen** für **Modell A**, **Modell B** und **Run 2** zusammen.  
Zielhardware: **1× RTX 4060 Ti 16 GB (`sm_89`)** mit 1:1-Umschaltung auf **H100 80 GB (`sm_90`)**.

---

## 1. Empirische Entscheidungsmatrix (aus 15 Mini-Experimenten)

| Komponente | Quelle | Status im 3B-Stack | Empirische Begründung (`minotaur_exp/`) |
| :--- | :--- | :--- | :--- |
| **Systems-Bundle B0** (`FA-2 + torch.compile + CCE + EoS-Packing + Selective Ckpt + QK-Norm + ReLU²`) | `Exp 0b / 0_sweep` | **Pflicht (A, B, Run 2)** | **−69.0 %** Aktivierungs-VRAM, `Val BPB = 1.3057` (`−0.157` vs. `0a`). `torch.compile` bringt **+40.2 % Speed**, `CCE` spart **1,562 MB** Peak-VRAM. |
| **Pure-BF16 + Stochastic Rounding + 8-bit Muon (`muon_lr=0.01`) + `sqrt(v)` 8-bit AdamW + LOMO + WSD + FP32-CPU-EMA** | `Exp 1a (Fix)` | **Pflicht (A, B, Run 2)** | **−50 %** Weight-VRAM, **−83.8 %** Optimizer-VRAM, **0 MB** globale Gradienten; `sqrt(v)`-Quantisierung + FP32-CPU-EMA (`update_every=10`) eliminierten alle Stabilitäts-/Eval-Bugs. |
| **CoLA Low-Rank + LFM3 Tri-Hybrid** (~50 % Conv $k=7$, ~25 % SWA, ~25 % Global MLA + Head-Gating + Partial RoPE) | `Exp 2a` | **Pflicht (A, B, Run 2)** | Erreicht mit halber Parameterzahl (`66.7M`, `133 MB`) praktisch `0b`-Qualität (`Val BPB = 1.3279`) bei **+9.9 %** höherem Durchsatz als `1a`. |
| **UltraMemV2 (1:4) + Sparse Row-Adafactor** | `Exp 3a` | **Pflicht (A, B, Run 2)** | Entkoppelt `2.42B` Fakten-Parameter vom `575M` Backbone; nur **−17.3 %** Speed-Delta (<20 %-Hürde), winziger Optimizer-State (`111.5 MB` bei 336M Proxy). |
| **Self-Growth** (`HyperCloning + GStack + Zero-Init UltraMemV2`) | `Exp 3b` | **Pflicht für Modell B** | Stage 1 läuft **>2× schneller**, erholt sich nach Growth sauber (`1.4316 -> 3.9133 -> 1.4225`). |
| **Warm-Start & Offline Top-16 Logit-Distillation** | `Exp 4b` | **Optional für Modell A** | Pipeline stabil; **nur mit starkem 7B–32B-Teacher** aktivieren (kleiner 124M `gpt2`-Teacher limitiert BPB). |
| **Huginn Sandwich Loop + MoR (35 %) + TBPTT (`k=1` / `k=2`)** | `Exp 5a / 5b` | **Basis für Run 2** | `5b` (MoR 35 % + TBPTT `k=1`) ist **+9.6 % schneller** als `5a` (`13.5k Tok/s`) bei nahezu identischem BPB (`1.3778` vs. `1.3672`). |
| **Modul E4 (`LFM3 Conv k=7 + YOCO-Loop + Head-Gating`)** | `Exp 6a` | **Optionales Upgrade Run 2** | Bester Loop-BPB (`1.3608`) innerhalb der `<10 %` Speed-Hürde (`−8.8 %`, `+32.9 MB` VRAM). |
| **APOLLO-Mini + Ada-FP8 (`sm_89`)** | `Exp 1b` | **Verworfen** | Rekord-Opt-VRAM (`79.3 MB`), aber `+0.308` BPB-Qualitätsverlust auf 150M-Proxy. |
| **SuperBPE (65k) + MTP (`k=2`)** | `Exp 2b` | **Vorerst verworfen** | `+22.6 %` Textdichte, aber 2. CCE-MTP-Head senkt Durchsatz (`−31 %`) & BPB auf kompaktem Backbone. |
| **Head-Only Rho-1++ + Self-JEST** | `Exp 4a` | **Vorerst verworfen** | Nur `1.004×` Sparse-Speedup (`no_grad`-Scoring + voller Backbone-Backward fressen Gewinn auf). |
| **Sakana CTM-Light (`E1 + E2 + E3`)** | `Exp 6b` | **`NO-GO`** | `−9.5 %` Speed-Verlust ohne Reasoning-Probe-Gewinn (`59.7 %` vs. `61.1 %`/`62.5 %`). |

---

## 2. Architektur-Diagramme

### 2.1 Gemeinsamer LFM3-CoLA-UltraMemV2 Block (Modell A & Modell B)

```mermaid
flowchart TD
    X["Input x (B, T, d_model)"] --> LN1["RMSNorm (Fused / Liger)"]
    LN1 --> MIX{"LFM3 Layer % 4"}
    MIX -->|"0, 2 (50%)"| CONV["DoubleGatedShortConv k=7 + CoLA + EoS-Mask"]
    MIX -->|"1 (25%)"| SWA["HybridAttention SWA (W=256/512) + MLA + QK-Norm + Head-Gate"]
    MIX -->|"3 (25%)"| GLOB["HybridAttention Global + MLA + Partial RoPE 0.5 + Head-Gate"]
    CONV --> R1["Residual + x"]
    SWA --> R1
    GLOB --> R1
    R1 --> LN2["RMSNorm"]
    LN2 --> MLP["CoLA ReLU2 MLP (Low-Rank Bottleneck)"]
    LN2 -.->|"Mittlere Layer nach Global-Attn (1:4)"| MEM["UltraMemV2 PKM (2x1 Tabelle, Top-16, Zero-Init Out)"]
    MLP --> R2["Residual + h"]
    MEM -.-> R2
    R2 --> OUT["Output (B, T, d_model)"]
```

### 2.2 Trainings-Pipelines im Vergleich (Modell A vs. Modell B vs. Run 2)

```mermaid
flowchart LR
    subgraph MA["Modell A (External Allowed)"]
        A1["Warm-Start (Minotaur Ckpt / HF / Minitron-Pruning)"] --> A2["Sparse Upcycling: Zero-Init UltraMemV2 (1:4)"]
        A2 --> A3["Haupttraining: CCE + optional Offline Top-16 KL-Distill (7B-32B Teacher)"]
        A3 --> A4["WSD-Cooldown + FP32-CPU-EMA"]
    end

    subgraph MB["Modell B (100% From Scratch)"]
        B1["Stage 1: Kompakter CoLA-LFM3 Backbone (~23M / ~180M) + SeqLen-Warmup"] --> B2["Self-Growth: HyperCloning (Width) + GStack (Depth) + Zero-Init UltraMemV2"]
        B2 --> B3["Stage 2: Voller 3B CoLA+UltraMemV2 Backbone (CCE)"]
        B3 --> B4["WSD-Cooldown + FP32-CPU-EMA"]
    end

    subgraph R2["Run 2 (Looped Reasoning — Loop-Upcycling)"]
        R2A["Run-1 Checkpoint (A oder B)"] --> R2B["Prelude (4L, inkl. 1x UltraMemV2)"]
        R2B --> R2C["Looped Core (12L, R in 1..4, Input-Injection, True-Zero tanh Gate, Per-Loop Norm, MoR 35%, TBPTT k=1/2, opt. E4 YOCO-Conv)"]
        R2C --> R2D["Coda (4L) -> CCE + Reasoning-Mix"]
    end
```

---

## 3. Skalierungs-Preset-Tabelle & Gemessene Parameter / VRAM-Budgets

Alle Parameterzahlen wurden direkt über `MinotaurModelA` / `MinotaurModelB` (`parameter_summary()`) verifiziert:

| Preset | `d_model` | Layer | CoLA-Rank | UltraMemV2 (`sqrt`, Tables, `val_dim`) | Backbone-Params | UltraMemV2-Params | **Gesamt-Params** | Weights (BF16) | Est. Peak VRAM (4060 Ti, LOMO + 8-bit Muon) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`test_small`** *(Start-Test)* | 768 | 16 | 0.25 (192) | `512`, 2, `512` | 66.70 M | 269.48 M | **336.19 M** *(Stage 1 B: 22.84 M)* | 672.4 MB | **~3.6–4.3 GB** *(gemessen)* |
| **`mid_500m`** *(Zwischenstufe)* | 1024 | 20 | 0.30 (320) | `768`, 2, `640` | 127.82 M | 756.55 M | **884.37 M** | 1.77 GB | **~5.5–6.5 GB** |
| **`target_3b`** *(Finale 3B)* | 2048 | 28 | 0.35 (720) | `1024`, 2, `1152` | 574.52 M | 2,420.00 M | **2.994 B** | 5.99 GB | **~11.5–13.5 GB** *(passt in 16 GB!)* |

### Warum `target_3b` sicher in 16 GB RTX 4060 Ti passt
- **Weights (Pure-BF16 + Stochastic Rounding):** `2.994B × 2 B ≈ 5.99 GB` (statt 12 GB bei FP32-Master).
- **Gradienten (LOMO Fused Backward-Optimizer Hook):** **`0.00 GB`** global (pro Parameter sofort nach Accumulate freigegeben).
- **Optimizer-States:**
  - `574.5M` Backbone in **8-bit Muon** (1× INT8 Buffer + FP32 Scales): **~0.58 GB**
  - `2.42B` UltraMemV2 in **Sparse Row-Adafactor** (`1` float32-Skalar pro Row): **~8.4 MB**!
- **Aktivierungen + CCE:** Dank Selective Checkpointing + Chunked CCE + `batch_size=2, seq_len=2048` **~4.5–6.0 GB** Peak.
- **FP32-EMA:** Liegt komplett auf **System-RAM (CPU)** (`update_every=10`), **0.00 GB GPU-VRAM**.

---

## 4. Hardware-Switch: RTX 4060 Ti (`sm_89`) $\leftrightarrow$ H100 (`sm_90`)

Über `--hardware rtx4060ti` bzw. `--hardware h100` in [configs.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/configs.py) schalten automatisch:

| Feature | `--hardware rtx4060ti` (`sm_89`) | `--hardware h100` (`sm_90`) |
| :--- | :--- | :--- |
| Selective Activation Checkpointing | `True` (spart ~69 % Aktivierungs-VRAM) | `False` (80 GB HBM3 erlaubt volle Aktivierungen) |
| LOMO Fused Backward Hook | `True` (0 MB globale Grads) | `False` (Standard-Clip + Step bei höherem Durchsatz) |
| CCE Chunk Size | `1024` | `2048` |
| `target_3b` Batch / Accum | `batch_size=2, grad_accum=2` | `batch_size=8, grad_accum=1` |
| Attention Kernel | FlashAttention-2 / PyTorch SDPA | FlashAttention-3 / PyTorch SDPA |

---

## 5. Run-2-Spezifikation & Erkenntnisse für die spätere Umsetzung

Die Konfiguration ist bereits als `Run2Config` in [configs.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/configs.py) hinterlegt:
- **Layout:** Huginn Sandwich (**4 Prelude-Layer** inkl. 1× UltraMemV2 außerhalb des Loops $\to$ **12 Core-Layer** mit $R \in [1, 4]$ $\to$ **4 Coda-Layer**).
- **Sparsity:** `MoR` (35 % aktive Tokens ab Loop 2) + `TBPTT k=1` (oder `k=2` falls Stabilitätsreserve nötig), optional **Modul E4** (`LFM3 Conv k=7` auf voller Sequenz + `YOCO Cross-Attention` auf aktiven MoR-Tokens).
- **Zwei Pflicht-Upgrades gegenüber `minotaur_exp` vor dem 3B-Loop-Start:**
  1. **True Zero-Init `tanh` Loop-Gate:** In `minotaur_exp` lieferte `sigmoid(0) = 0.5` bereits am Start 50 % Core-Mischung. Für echtes verlustfreies Loop-Upcycling `tanh(gate)` (startet exakt bei `0.0`) oder `sigmoid(bias=-4.0)` verwenden.
  2. **Größeres Reasoning-Curriculum:** Für echtes Test-Time-Scaling ($R=4/8 > R=1$) reicht ein 15 %-Synthetik-Mix mit 150 Samples nicht — im Run-2-Training auf breitere Multi-Step-Math-, Code- und Logik-Daten setzen.

---

## 6. Code-Dateien & Einstieg

- [configs.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/configs.py) — `ModelAConfig`, `ModelBConfig`, `Run2Config`, `HardwareProfile`
- [layers.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py) — Gemeinsame Backbone-Module (`CoLALinear`, `DoubleGatedShortConv`, `HybridAttention`, `UltraMemV2Layer`, `MinotaurBackbone`)
- [model_a.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/model_a.py) — `MinotaurModelA` (Warm-Start / Pruning / Cloning + Offline Top-K Distill)
- [model_b.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/model_b.py) — `MinotaurModelB` (100 % From Scratch + `build_stage1` + `grow_to_target`)
- [losses.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/losses.py) — Chunked Cut Cross-Entropy + Top-K KL-Loss
- [optim.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/optim.py) — `Pure-BF16+SR`, `8-bit Muon`, `sqrt(v)` 8-bit AdamW, `Sparse Row-Adafactor`, `LOMO`, `WSD`, `FP32-CPU-EMA`
- [data.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/data.py) — `fineweb_edu`/`tinystories`-Memmap-Loader (nutzt direkt den vorhandenen Cache in `minotaur_exp/cache/`) & Offline-Distill-Cache
- [train.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/train.py) — Einheitlicher CLI-Trainer für Modell A & Modell B
