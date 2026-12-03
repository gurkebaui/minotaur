# Minotaur — Schonungsloses Red-Team-Review (Code, Experimente, Architektur, Continual Learning & Pitch)

**Geprüfte Grundlagen:**
- [MINOTAUR_CL_AND_PRETRAINING_REVIEW.md](file:///home/henry/Documents/Henry/minotaur/minotaur_models/MINOTAUR_CL_AND_PRETRAINING_REVIEW.md)
- [Experiments.md](file:///home/henry/Documents/Henry/minotaur/Experiments.md), [Run2_Exp.md](file:///home/henry/Documents/Henry/minotaur/Run2_Exp.md), [ARCHITECTURE.md](file:///home/henry/Documents/Henry/minotaur/ARCHITECTURE.md)
- Gesamte Experiment-Suite in `minotaur_exp/` inkl. [master_experiment_report.md](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/logs/master_experiment_report.md), aller `summary_*.md` / `run_*.log` und [ab_ultramem_test.py](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/ab_ultramem_test.py)
- Gesamter Produktionscode in `minotaur_models/` (`layers.py`, `optim.py`, `model_a.py`, `model_b.py`, `run2.py`, `train.py`, `data.py`, `losses.py`, `kernels.py`, `configs.py`)
- Direkte Live-Forensik auf echten Checkpoints (`mid_500m/checkpoint_final.pt`, `target_3b`, sowie `minotaur_exp`-Checkpoints `0b`, `2a`, `3a`, `5a`, `6a`, `6b`)

---

## Executive Verdict: Die 6 unbequemen Wahrheiten vorweg

1. **Fast euer gesamtes empirisches Fundament (`minotaur_exp`) ist durch stille Code-Bugs und Confounds ungültig.** FlashAttention-2 lief in keinem einzigen der 15 Experimente. `Exp 4b` destillierte für 97,9 % der Batches Logits völlig fremder Dokumente. `Exp 2b` warf Phase 1 von SuperBPE weg. `Exp 5a/5b` verwarfen beim Upcycling 48 von 80 Mixer-Tensoren. Die Reasoning-Probes hatten 37,5–45,8 % exaktes Train/Val-Leakage und einen trivialen 1-Token-Brackets-Bug. Und `Exp 0b` (simples Dense + AdamW, **kein** CoLA, **kein** LFM3, **kein** Muon, **kein** LOMO) schlug euer hochgejubeltes `Exp 2a` in **halber Zeit (45 min vs. 90 min)** bei **+30 % mehr Speed** und **`0/16` toten Layern**.
2. **Ihr habt bisher in NULL Experimenten gezeigt, dass `UltraMemV2` bei gleicher Wanduhr-Zeit überhaupt hilft.** In `3a`, `3b` und `ab_ultramem_test.py` verlor UltraMemV2 **jedes einzelne Mal** gegen „ohne UltraMem“. Und die 99,4 % toten Slots in `mid_500m` waren eine **selbstgebaute Portierungs-Regression**: Ihr habt beim Übertrag von `minotaur_exp` nach `minotaur_models` stillschweigend die Load-Balance-Loss und die richtige Key-Initialisierung gelöscht (`3a` hatte 20,7 % Utilization in 16k Tokens, `mid_500m` nur 0,5 % in 65k Tokens).
3. **Eure Forensik-Diagnose für die 14/20 toten MLPs und 2 toten Mixer war halb-blind.** Live-Messungen an `mid_500m/checkpoint_final.pt` beweisen: `L16` und `L19` Mixer sind **sehr wohl** aufgewacht (`norm = 9–11`), starben danach aber an **`CoLALinear`-`SiLU`-Negativ-Sättigung** (`out_proj.down < -15` $\implies$ `SiLU = 0.0` in BF16). Auch `L04` und `L08` MLPs starben nicht an `ReLU²`, sondern an `w_out.down < -100` $\implies$ `SiLU = 0.0`. Euer Fix „`CoLA-SwiGLU` statt `ReLU²`“ heilt diese Todesfalle **nicht**, solange `CoLALinear` weiter `F.silu` in jeder Projektion versteckt.
4. **Euer Plan für Gate 1–3 ist massives Kitchen-Sink-Over-Engineering für eine 288-GB/s RTX 4060 Ti.** `mHC`, `Gated DeltaNet`, `QK-Clip` (ihr habt schon `QK-Norm`, und FA-2 liefert keine Max-Logits!), `NorMuon`, `Value Residual`, `LOMO` (spart bei `ga > 1` 0 MB!), `Self-Growth` und `TDQKR` fressen eure Bandbreite und Debugging-Wochen auf. Und euer Zeitbudget (`3–4B` Tokens in `36–48 h`) ist physikalisch unmöglich: Realistisch braucht ihr **`60–100 Stunden`**.
5. **Euer Continual-Learning-Design hat vier mathematische Bruchstellen.** 1D-Bias-Balancing ($b_r, b_c$) balanciert keine 2D-Product-Keys und zerstört obendrein die Zipf-IDF-Verteilung, die `SMFT` braucht. Conflict-Detection über „hohe Key-Ähnlichkeit + hoher Loss“ produziert massive False Positives auf jedem normalen neuen Fakt. Run-2 Multi-Hop Looping (`MQuAKE`) ist mit `tbptt_k=1` (Gradienten in Loop 0 abgeschnitten!), `MoR+Conv`-Indizierungsbug und Output-Raum $\neq$ Query-Raum konzeptionell kaputt. Und `SDFT`/`RLVR` scheitern am fehlenden ICL eines 127M-Backbones sowie am fehlenden KV-Cache.
6. **Der Pitch gegen `LFM2-700M` / `LFM2.5-350M` mit `3–4B` Tokens zerstört eure Glaubwürdigkeit.** Das ist ein Faktor **2.500× bis 7.000× weniger Trainingsdaten** (`10T–28T` vs. `3–4B`). Jeder ML-Gutachter sortiert so einen Pitch nach 90 Sekunden aus — genauso wie „7 % Common Corpus = EU-AI-Act-sauber“ und reine Iso-FLOP-Baselines ohne Iso-Wallclock.

---

## Teil 1 — Schonungsloses Audit der bisherigen Experimente (`minotaur_exp/`, `Experiments.md`, `Run2_Exp.md`)

Eure gesamte `ARCHITECTURE.md` und der aktuelle `minotaur_models`-Stack stützen sich auf „empirisch validierte `GO`-Entscheidungen“ aus [master_experiment_report.md](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/logs/master_experiment_report.md). Ein direktes Code- und Checkpoint-Audit zeigt: **Die meisten dieser Verdicts halten keiner Überprüfung stand.**

### 1.1 Systematische Infrastruktur-Bugs in `minotaur_exp/`

1. **`FlashAttention-2` lief in KEINEM EINZIGEN Experiment (`0b`–`6b`)!**
   - In [attention.py#L225-L255](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/model/attention.py#L225-L255) steht:
     ```python
     needs_custom_mask = (self.window_size is not None) or (doc_ids is not None) or (q_positions is not None)
     if _flash_attn_func is not None and self.use_flash_attn and not needs_custom_mask ...:
     ```
   - Da ab `0b` **überall `use_doc_masking = True`** war (`doc_ids is not None`), war `needs_custom_mask` **immer `True`**.
   - Jedes einzelne Experiment fiel still auf `F.scaled_dot_product_attention(..., attn_mask=bool_mask)` mit einer materialisierten `(B, 1, 1024, 1024)`-Maske zurück. Gleichzeitig war `Liger-Kernel` gar nicht installiert (`no_fused_ops` war sogar minimal schneller als `0b`: `13.365` vs. `13.169 Tok/s`).
2. **`DoubleGatedShortConv` lief mit `unfold`-Speicherexplosion statt Triton-Kernel:**
   - [conv_mixer.py#L51-L59](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/model/conv_mixer.py#L51-L59) hatte keinen Triton-Kernel, sondern erzeugte bei jeder Dokumentgrenze `u_pad.unfold(dim=-1, size=7)` (7× Speichertraffic). Erst in `minotaur_models/kernels.py` wurde das gefixt.
3. **Automatische Go/No-Go-Auswertung lief komplett leer (`Verdict = REF` in jedem Log):**
   - Weil jedes Experiment einzeln gestartet wurde, enthielt `all_results` in [run_experiments.py#L94](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/run_experiments.py#L94) immer nur 1 Eintrag $\implies$ jede `summary_*.md` druckte `REF`. Alle `GO`/`NO-GO`-Urteile in `master_experiment_report.md` wurden nachträglich manuell vergeben — und dabei wurden eindeutige Verfehlungen durchgewinkt.
4. **Massiv unterdimensionierte Daten vs. Spezifikation:**
   - [Experiments.md#L14-L16](file:///home/henry/Documents/Henry/minotaur/Experiments.md#L14-L16) verlangte `300M–500M` Trainings-Tokens (Text + Code) und `10M` Val-Tokens. [suite_config.yaml#L37-L38](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/suite_config.yaml#L37-L38) trainierte real nur auf `50M` reinen `fineweb_edu`-Tokens (ohne Code) und evaluierte per Sampling *mit Zurücklegen* auf `131k` Tokens (`32 × 4 × 1024`).
5. **Doppelte `grad_accum_steps`-Division im LOMO-Hook (`minotaur_exp`):**
   - [train_eval.py#L404](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/train_eval.py#L404) teilte den Loss durch `grad_accum_steps`, und [muon_8bit.py#L366-L367](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/optim/muon_8bit.py#L366-L367) teilte `g` nochmals durch `grad_accum_steps` ($1 / \text{ga}^2$). Nur weil überall `ga=1` stand, explodierte das nicht.

---

### 1.2 Experiment-für-Experiment-Obduktion (`0a` bis `6b` + `ab_ultramem`)

| ID | Altes Verdict | Wahres Red-Team-Verdict | Harter Befund aus Code, Logs & Checkpoints |
| :--- | :---: | :---: | :--- |
| **`0a` vs. `0b`** | `GO (B0)` | **CONFOUNDED / SPEEDUP VERFEHLT** | **3 fatale Confounds:** (1) `0a` lief **25 Min** (`4.290` Steps), `0b` lief **45 Min** (`8.594` Steps = **2× so viele Tokens!**). Der BPB-Gewinn (`1.4628 -> 1.3057`) ist größtenteils schlicht doppelte Trainingszeit. (2) `0a` nutzte **SwiGLU** (`177M` Params, `708 MB`), `0b` nutzte **ReLU²** (`139M` Params, `557 MB` = **21 % kleineres Modell**). (3) Trotz 21 % kleinerem Modell erreichte `0b` nur **`1.12×` Speedup** statt der in [Experiments.md#L40](file:///home/henry/Documents/Henry/minotaur/Experiments.md#L40) geforderten **`>= 1.3×`** (weil FA-2 nie lief!). **Wichtigster echter Befund:** `0b` (Dense + AdamW) hatte **`0/16` tote MLPs** und schlug in 45 Min jedes spätere 90-Min-Experiment! |
| **`1a`** | `GO` *(PARTIAL)* | **UNGÜLTIG / FAIL** | Hatte wegen BF16-EMA **nie eine gültige Val-BPB-Messung** (`2.5321*`), lief **30 % langsamer** als `0b` (`9.245` vs. `13.169 Tok/s`) und verfehlte [Experiments.md#L53](file:///home/henry/Documents/Henry/minotaur/Experiments.md#L53) („muss `B0` im BPB pro Stunde klar schlagen“). Schleppte gleichzeitig den Muon-Norm-Explosionsbug und das kaputte per-Param-LOMO-Clipping ein. Nach dem EMA-Fix wurde `1a` **nie wiederholt**. |
| **`1b`** | `NO-GO` | **NO-GO (aber schlecht isoliert)** | Mischte 4 Änderungen (`Ada-FP8`, `COAT`, `APOLLO-Mini`, `Head-Gating`). [muon_8bit.py#L293-L295](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/optim/muon_8bit.py#L293-L295) implementierte `APOLLO-Mini` als skaliertes SGD ohne Momentum-Richtung (`g * scale_ratio`), und [precision.py#L71-L130](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/optim/precision.py#L71-L130) machte 6 ungefuste Per-Tensor-Quantisierungen + 3 `contiguous()`-Transposes pro Layer. Trotzdem bleibt `NO-GO` für 4060 Ti richtig (FP8 lohnt bandbreitenbedingt bei 150M–500M nicht). |
| **`2a`** | `GO` | **SCHLECHTER ALS `0b`!** | **Der größte Selbstbetrug der Suite:** `2a` (`CoLA + LFM3 + Muon + LOMO`) lief **90 Min** und erreichte `BPB = 1.3279` bei `10.164 Tok/s`. Das simple Dense-Modell **`0b`** lief nur **45 Min (halbe Zeit!)** und erreichte **`BPB = 1.3057`** bei **`13.169 Tok/s` (+30 % schneller!)**. Live-Check an `2a/checkpoint.pt`: **Bereits `3/16` MLPs tot** (vs. `0/16` bei `0b`)! `2a` wurde nur als `GO` gefeiert, weil es gegen das kaputte `1a` (`2.5321*`) verglichen wurde. |
| **`2b`** | `NO-GO` | **CODE-BUG (kein SuperBPE)** | In [tokenizer.py#L58-L82](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/data/tokenizer.py#L58-L82) wird Phase-1-`tok` trainiert **und anschließend komplett weggeworfen**! Zeile 74 baut ein frisches `tok2` ohne Whitespace-Split (`use_regex=False`) auf winzigen 2.000 Dokumenten ([train_eval.py#L586](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/train_eval.py#L586)). SuperBPE wurde also nie echt getestet; gleichzeitig vermischt mit `MTP k=2`. (Dass `65k + MTP` für 67M Backbone zu schwer ist, stimmt dennoch.) |
| **`3a`** | `GO` *(PARTIAL)* | **FAIL (Qualität)** | Lief 90 Min, erreichte `BPB = 1.4017` — **`+0.074` schlechter** als `2a` (`1.3279`) bei `-17,3 %` Speed. Verfehlte [Experiments.md#L80](file:///home/henry/Documents/Henry/minotaur/Experiments.md#L80) („muss BPB von `2a` deutlich schlagen“). **Aber entscheidende Entdeckung:** `3a/checkpoint.pt` hatte **`20,74 %` Slot-Utilization in nur 16k Tokens** (`top1k = 24,2 %`, `keys_norm = 0,57–1,01`) — 33× gesünder als `mid_500m`, weil [memory.py#L80-L82](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/model/memory.py#L80-L82) eine Aux-Load-Balance-Loss und `std = 1/sqrt(half_k)` hatte! |
| **`3b`** | `GO` | **FAIL (Qualität & Bug)** | Erreichte `BPB = 1.4225` (schlechter als `3a` **und** `+0.095` schlechter als `2a` trotz 14.081 Steps). Beim Growth sprang BPB von `1.4316 -> 3.9133`, weil [growth.py#L33-L79](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/model/growth.py#L33-L79) `tok_emb` verdoppelte ohne `ln_f`/Logit-Scale anzupassen und `DoubleGatedShortConv.in_proj` quer über `[b_gate, c_gate, x_v]` tilte. |
| **`ab_ultramem`** | *(ignoriert)* | **FAIL für UltraMem** | In [summary.json](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/logs/2026-11-29_10-05-44_ab_ultramem/summary.json) (2×10 Min in `minotaur_models`): **Ohne UltraMem** `val_bpb_raw = 1.5847` (`12.374 Tok/s`) vs. **Mit UltraMem** `val_bpb_raw = 1.5985` (`11.384 Tok/s`). UltraMem verlor in **jedem** kontrollierten Vergleich (`3a`, `3b`, `ab_ultramem`). |
| **`4a`** | `NO-GO` | **NO-GO (korrekt, schlechte Impl.)** | [pipeline.py#L240-L270](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/data/pipeline.py#L240-L270) machte für `Self-JEST` einen kompletten `2×`-Superbatch-Forward, [train_eval.py#L354-L360](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/train_eval.py#L354-L360) nochmal einen extra CCE-Forward für `Rho-1++`, und der Backbone-Backward lief weiter auf 100 % der Tokens (`1.004×` Speedup). |
| **`4b`** | `INFO` | **TOTALER DATENMÜLL-BUG** | [distill.py#L81](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/data/distill.py#L81): `idx = [i % self.n_cached for i in indices]` auf `48.780` Dataset-Chunks bei `1.024` gecachten Teacher-Chunks! **In 97,9 % aller Trainings-Batches bekam der Student Text von Chunk `#34.512`, wurde aber per KL-Loss auf GPT-2-Logits des völlig fremden Chunks `#720` trainiert!** Das schlechte BPB (`1.6219`) lag nicht an der Größe von GPT-2, sondern an purer Zufalls-Destillation. |
| **`5a` / `5b`** | `GO` *(PARTIAL)* | **KOMPLETT UNGÜLTIG** | **4 tödliche Bugs:** (1) [suite_config.py#L307-L362](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/suite_config.py#L307-L362) vergaß `use_lfm3_hybrid=True, use_mla=True, use_head_gating=True` $\implies$ beim Upcycling von `2a` wurden **48 von 80 Mixer-Tensoren verworfen** und durch frischen Zufall ersetzt! (2) `loop_gate` (`768×768`) fiel unter Muon (`norm = 73,2`!) $\implies$ Raw-Logits in `[-2.019, +2.402]`, `72,4 %` der Gates komplett auf `0.000` gesättigt! (3) **Probes waren kaputt & geleakt** (s. u.). (4) [profiler.py#L148](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/eval/profiler.py#L148) wertete `acc4 >= acc1` (`62,5 % >= 62,5 %`) fälschlich als `PASS`! |
| **`6a` (E4)** | `GO` *(PARTIAL)* | **CONFOUNDED & ABWEICHEND** | Lief **75 Min zusätzlich auf `5a` aufbauend** (165 Min kumulativ vs. 90 Min bei `5a`!). Der winzige BPB-Unterschied (`1.3608` vs. `1.3672`) ist reine Extra-Trainingszeit, kein Beweis für Modul E4. Außerdem implementierte [run2.py#L183-L195](file:///home/henry/Documents/Henry/minotaur/minotaur_models/run2.py#L183-L195) später überhaupt kein YOCO-Cross-Attention-Core aus [Run2_Exp.md](file:///home/henry/Documents/Henry/minotaur/Run2_Exp.md), sondern nur eine einzelne `yoco_conv` vor dem Loop! |
| **`6b` (CTM)** | `NO-GO` | **UNGÜLTIGER TEST** | Verstieß gegen den Ablationsplan in [Run2_Exp.md#L65-L71](file:///home/henry/Documents/Henry/minotaur/Run2_Exp.md#L65-L71) (bündelte `E1+E2+E3` zusammen statt V1/V2/V3 einzeln). `ctm.sync_proj.weight` (`768×256`) fiel unter Muon (`muon_lr=0.01`) und **explodierte von Zero-Init auf `norm = 128,87`**, sodass Rauschen direkt in die Coda geschossen wurde. `E2` Certainty-Loss sah wegen `no_grad_loops` nur die letzten `tbptt_k = 2` Ticks (bei `R=1` nur 1 Tick). Fazit: CTM-Light wurde nie sauber getestet (trotzdem richtig, es für die 4060 Ti zu streichen!). |

### 1.3 Die zerstörten Reasoning-Probes ([reasoning_probes.py](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/eval/reasoning_probes.py))

Die vermeintliche Stabilität von `62,5 %` über `R = 1, 2, 4, 8` in `Exp 5a/5b/6a/6b` war eine reine Illusion:
1. **Massives Train/Val-Leakage:** [train_eval.py#L614](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/train_eval.py#L614) erzeugte nur **`150`** Trainings-Samples (50 pro Task), die per `reasoning_mix_ratio = 0.15` hundertfach auswendig gelernt wurden. Exakte Überlappung mit den 72 Val-Probes:
   - `Parity`: **`9/24` (`37,5 %`) exakte Kopien** im Training! Bei 50 % Ratewahrscheinlichkeit auf den restlichen 15 ergibt das erwartet `68,75 %` — exakt eure gemessenen `62,5–70,8 %`! Das Modell hat **null** Parität gelernt.
   - `Brackets`: **`11/24` (`45,8 %`) exakte Kopien** im Training!
2. **Kaputter Brackets-Generator ([reasoning_probes.py#L31-L38](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/eval/reasoning_probes.py#L31-L38)):**
   ```python
   opens = " ".join(p[0] for p in stack)
   closes = " ".join(p[1] for p in reversed(stack[:-1]))
   ans = f" {stack[0][1]}"
   ```
   `stack[:-1]` lässt die **innerste** Klammer weg statt der äußersten (syntaktisch falsch!) — und noch schlimmer: `ans` ist **immer** das Gegenstück zu `opens[0]` (dem allerersten Zeichen des Prompts!). Das ist ein trivialer 1-Token-Lookup ohne Stack-Tiefe $\implies$ deshalb `100,0 %` schon bei `R = 1`!
3. **Kaputte Arithmetik-Auswertung ([reasoning_probes.py#L79](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/eval/reasoning_probes.py#L79)):**
   - Geprüft wird ausschließlich `a_ids[0]` (erstes Antwort-Token). **`6/24` (`25 %`)** der Arithmetik-Antworten sind negativ oder mehrteilig (z. B. `" -14"` $\to$ prüft nur das Minuszeichen!).

---

## Teil 2 — Forensik-Audit von `minotaur_models/` & Kritik an den vorgeschlagenen Fixes

### 2.1 Live-Beweis am Checkpoint: Warum eure Dead-Layer-Diagnose halb-blind war

Eure Forensik in [MINOTAUR_CL_AND_PRETRAINING_REVIEW.md#L219-L254](file:///home/henry/Documents/Henry/minotaur/minotaur_models/MINOTAUR_CL_AND_PRETRAINING_REVIEW.md#L219-L254) nennt `ReLU²` als Haupttäter für 14/20 tote MLPs und behauptet, `L16` & `L19` Mixer seien nach der `Self-Growth`-Nullung „nie mehr aufgewacht“.

Direkte Aktivierungsmessungen auf `mid_500m/checkpoint_final.pt` widerlegen das:

| Layer | Modul | Bisherige Diagnose | Tatsächlicher Live-Befund am Checkpoint |
| :--- | :--- | :--- | :--- |
| **L16** | `conv` Mixer | „Nach Growth-Nullung nie aufgewacht“ | **FALSCH!** `in_proj` feuert mit `||xv|| = 912.6`, `out_proj.up` wuchs von `0` auf `norm = 11.13`. Aber `out_proj.down(y)` hat **`max = -27.68`** $\implies$ **`SiLU(-27.68) = 0.0` (BF16-Underflow & Gradient = 0)!** |
| **L19** | `global_attn` Mixer | „Nach Growth-Nullung nie aufgewacht“ | **FALSCH!** Attention-Output hat `||a_flat|| = 105.5`, `out_proj.up` wuchs auf `norm = 9.12`. Aber `out_proj.down(a_flat)` liegt komplett in **`[-147.89, -15.38]`** $\implies$ **`SiLU = 0.0`!** |
| **L04** | `conv` MLP | „`ReLU²` tot“ | **FALSCH!** `w_in.up` erreicht **`+118.9`** (`ReLU² = 14.137`!). Dieser quadratische Spike drückt `w_out.down` auf **`[-20.352, -181.6]`** $\implies$ **`CoLA-SiLU` tot (`0.0`)!** |
| **L08** | `conv` MLP | „`ReLU²` tot“ | **FALSCH!** `w_in.up` erreicht **`+181.0`** (`ReLU² = 32.761`!). `w_out.down` liegt in **`[-49.683, -114.1]`** $\implies$ **`CoLA-SiLU` tot (`0.0`)!** |
| **L1–3, L5–7, L9–11** | MLPs | „Spikes töteten 14/20 MLPs“ | **Unvollständig!** `L1, L2, L3` waren **`Copy=False`** (bereits in Stage 1 tot!). Durch `cyc_src = (cyc_dst * 2) // 5` in [model_b.py#L124](file:///home/henry/Documents/Henry/minotaur/minotaur_models/model_b.py#L124) (`0,0,0,1,1`) hat `Self-Growth` **tote Stage-1-Blöcke einfach verdreifacht** (`L5–7`, `L9–11`)! |

**Konsequenz für euren Fix:** In `L16` und `L19` gibt es **kein `ReLU²`**. Wenn ihr nur `ReLU²` durch `CoLA-SwiGLU` ersetzt, aber **`CoLALinear` mit `F.silu` in `out_proj`, `q_proj`, `in_proj` und `w_out` beibehaltet** ([layers.py#L197](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L197)), bleibt die **BF16-`SiLU`-Negativ-Todesfalle ($z < -15$)** voll scharf!

---

### 2.2 Sechs weitere Code- & Mathe-Bugs in `minotaur_models/`, die ihr übersehen habt

1. **Euer `Moonlight`-Muon-Fix (Zeile 286) ist eine 3,6× schlimmere Explosionsfalle!**
   - Ihr schreibt: `0.2 * sqrt(max(out, in))` + „saubere muP-Übertragung“.
   - **Rechenfehler:** Moonlights `0.2 * sqrt(max(out, in))` passt den Update-RMS an **AdamW (`lr = 3e-4`)** an — **nicht** an `muon_lr = 0.01`! Auf `in_proj.up` (`3072 × 320`) ergibt `0.2 * sqrt(3072) * 0.01 = 0.1109` (3,6× größer als euer alter Bug `0.031`!).
   - Außerdem ist Moonlight **kein** spektrales muP für schmale CoLA-Matrizen. Echtes spektrales muP für Muon ist $\Delta W = -\eta_{\text{muon}} \sqrt{d_{\text{out}} / d_{\text{in}}} \cdot O$ **ohne** `max(1.0, ...)`-Clamp (in [optim.py#L346](file:///home/henry/Documents/Henry/minotaur/minotaur_models/optim.py#L346) wurden alle `down`-Matrizen `320 × 1024` auf `1.0` statt `0.559` geclampt!) mit `wd = 0.1` — **oder** Moonlight mit `lr = 3e-4`, aber niemals beides vermischen.
2. **`LOMO` zerstört Gradient-Clipping UND spart bei `grad_accum > 1` 0 MB VRAM:**
   - [optim.py#L449-L470](file:///home/henry/Documents/Henry/minotaur/minotaur_models/optim.py#L449-L470) clippt jeden der ~200 Parameter einzeln auf `1.0` (erlaubt Global-Norm bis `~14` vor erstem Clip und verzerrt das Layer-Verhältnis bei Spikes).
   - Sobald ihr `grad_accum_steps > 1` für `Batch 32k–65k` setzt, akkumuliert PyTorch alle `p.grad` über `ga-1` Microbatches im VRAM ([optim.py#L441](file:///home/henry/Documents/Henry/minotaur/minotaur_models/optim.py#L441)) — **`LOMO` spart dann exakt `0 MB`!** Und bei `mid_500m` (`127,8M` Backbone = `255 MB` Gradienten) ist LOMO auf einer 16-GB-GPU (Peak war 2,87 GB!) reine Selbstsabotage.
3. **Doppelte `res_scale`-Initialisierung bei `CoLALinear`:**
   - [layers.py#L617](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L617) matcht `"out_proj" in name or "w_out" in name` auf **beide** Faktoren `.down` und `.up` $\implies$ Residual-Blöcke starten skaliert mit $1 / (2 L)$ statt $1 / \sqrt{2 L}$.
4. **`ModelEMA` erzeugt UltraMem-Routing-Mismatch:**
   - [optim.py#L618](file:///home/henry/Documents/Henry/minotaur/minotaur_models/optim.py#L618) schließt `ultramem.values` aus, mittelt aber `q_proj`, `keys1`, `keys2` und `out_proj` per EMA. Bei [train.py#L584](file:///home/henry/Documents/Henry/minotaur/minotaur_models/train.py#L584) werden also verzögerte EMA-Keys auf ungemittelte Raw-Values gematcht — tödlich für diskrete `topk`-Indizes, sobald UltraMem wirklich trainiert.
5. **Null Validierung auf Deutsch:**
   - [train.py#L90-L97](file:///home/henry/Documents/Henry/minotaur/minotaur_models/train.py#L90-L97) evaluiert ausschließlich `primary_meta` (`fineweb_edu`). Ihr hattet nicht nur einen `avg_bpt`-Bug, sondern **überhaupt keinen deutschen Validation-BPB**.
6. **Selbstgebaute UltraMemV2-Portierungs-Regression:**
   - Beim Port von [minotaur_exp/model/memory.py](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/model/memory.py) nach [minotaur_models/layers.py#L406-L460](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L406-L460) habt ihr (a) `keys` Init von `1/sqrt(64) = 0.125` auf `0.02` gedrückt, (b) die Load-Balance-Aux-Loss gelöscht, (c) `k_cand` von `16` (`256`-Gitter) auf `8` (`64`-Gitter) halbiert und (d) `num_tables` auf `1` gesetzt. Genau das verursachte den Absturz von `20,7 %` (16k Toks in `3a`) auf `0,5 %` (65k Toks in `mid_500m`).

---

### 2.3 Warum DeepSeek-V3 Bias-Balancing auf Product-Keys mathematisch bricht

Ihr schlagt vor, DeepSeek-V3 Aux-Loss-Free Bias-Balancing ($b_r, b_c$) auf das Product-Key-Gitter (`s1 + s2`) zu setzen und in Gate 0 **`>75 %` aktive Slots in `65k` Tokens** zu verlangen.

1. **1D-Marginal-Balance $\neq$ 2D-Joint-Balance (Diagonal-Gegenbeispiel):**
   - Wenn ausschließlich die $K$ Diagonal-Slots $(0,0), (1,1), \dots, (K-1, K-1)$ getroffen werden, sind **alle Zeilen- und Spaltensummen zu 100 % perfekt uniform** ($b_r, b_c$ sehen **null** Imbalance!), während **$(K-1)/K = 99,87\%$** der $K^2$ Slots tot bleiben!
   - Weil `q1` und `q2` lineare Projektionen desselben `h` sind, sind sie stark korreliert und treffen eine niedrigdimensionale Untermannigfaltigkeit im $K \times K$-Gitter. 1D-Biases zwingen nur Zeilen/Spalten dran, retten aber die Off-Manifold-Slots nicht. 2D-Biases $B \in \mathbb{R}^{K \times K}$ wiederum zerstören die $O(\sqrt{M})$-Lookup-Komplexität.
2. **Euer Gate-0-Kriterium (`>75 %` in `65k` Tokens) ist ein Coupon-Collector-Widersinn:**
   - Auf `mid_500m` ($M = 589.824$, $L = 65.536 \times 16 = 1.048.576$ Lookups $\implies \lambda = 1.778$) schafft selbst ein **komplett zufälliger Noise-Router** maximal $1 - e^{-1.778} = \mathbf{83,1\%}$.
   - Auf echter Zipf-Sprache (`"the"`, `"der"`, `"."`, `","`) `>75 %` in 65k Tokens zu erzwingen bedeutet, dass der Router semantisch kaputt sein **muss** (er prügelt häufige Wörter dauernd in fremde Slots).
3. **Tödlicher Selbstwiderspruch zu SMFT:**
   - `SMFT` (Teil 1) braucht zwingend hohe $\text{DF}_{\text{bg}}$ für generische Slots und niedrige $\text{DF}_{\text{bg}}$ für seltene Fakten-Slots. Aggressives Bias-Balancing bügelt $\text{DF}_{\text{bg}}$ flach $\implies$ $\text{IDF}(i) \approx \text{const}$ $\implies$ **TF-IDF kollabiert zu reinem TF und zerstört euer Gate-2-Schutzprinzip!**
4. **Bonus-Fehler in eurer TDQKR-Formel (Zeile 67):**
   - $S_{\text{grid}} = \mathbf{S}_{\text{row}} \cdot \mathcal{C} \cdot \mathbf{S}_{\text{col}}^\top$ erfordert rank-$r$-Faktoren $S_{\text{row}}, S_{\text{col}} \in \mathbb{R}^{K \times r}$ und multiplikatives Upper-Bound-Pruning (SVD von $\mathcal{C}$) — nicht euer additives `s1 + s2` mit 1D-Bias.

---

## Teil 3 — Over-Engineering- & Hardware-Realitätscheck (`1× RTX 4060 Ti 16 GB`, `sm_89`)

Eine RTX 4060 Ti 16 GB (`AD106`) hat nur **288 GB/s Bandbreite** (128-Bit-Bus, **11,6× weniger** als eine H100) und **~44 TFLOPs** BF16 (FP32-Acc). Sie ist chronisch **memory-bandwidth-bound**.

### 3.1 Komponenten-Triage für die 4060 Ti

| Modul | Urteil | Begründung auf `sm_89` (288 GB/s) |
| :--- | :---: | :--- |
| **`mHC` (4 Streams + Sinkhorn)** | **STREICHEN** | 4× Residual-Traffic + 10–20 Sinkhorn-Iterationen/Layer = hunderte Mini-Kernels. Die „6 % Overhead“ stammen von DeepSeeks handgeschriebenen H800-Kernels bei `d >= 4096`. Auf 4060 Ti in PyTorch + Selective Ckpt kostet das real **25–45 % Speed** und sprengt genau den Aktivierungs-VRAM, den ihr für `Batch 32k` braucht. |
| **`Gated DeltaNet`** | **STREICHEN** | Bei `seq_len = 1024` (Gate 0/1/3) komplett redundant zu `SWA=256` + 25 % `Global MLA`. Braucht externe `fla`-Triton-Kernels (heikel mit `doc_ids`/`cu_seqlens` + `torch.compile`). Als „Zeitskala-1-Memory“ bei 4k–8k Kontext unsinnig, weil Global MLA dort bereits exakten, verlustfreien KV-Zugriff hat! |
| **`QK-Clip` (Kimi K2)** | **STREICHEN** | Ihr habt **bereits `QK-Norm`** ([layers.py#L334-L336](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L334-L336)). Kimi K2 braucht `QK-Clip` nur, weil es *ohne* QK-Norm trainiert. Noch absurder: **FlashAttention-2 gibt gar keine Max-Attention-Logits aus** — ihr müsstet eine $O(T^2)$-Matrix materialisieren! |
| **`LOMO` (auf `mid_500m`)** | **STREICHEN** | Spart bei `ga > 1` **0 MB**, bei `ga = 1` nur `255 MB` auf 16 GB VRAM, bricht aber Global-Norm-Clipping und bremst. |
| **`Self-Growth` (auf `mid_500m`)** | **STREICHEN** | War in `3b` schlechter als `3a`, killt Optimizer-/EMA-State, klonte tote Layer und macht Iso-FLOP-Baselines angreifbar. |
| **`NorMuon` & `Value Residual`** | **STREICHEN** | Extra-States/Kernels auf winzigen Matrizen; `Value Residual` passt nicht sauber zu LFM3 (Layer 0 ist `Conv` ohne `V`!). Behaltet höchstens **Polar Express** (5 Koeffizienten-Zeilen, 0 Overhead) + **CWD** (3 Zeilen). |
| **`TDQKR` + `4 Tables` (Loop)** | **VEREINFACHEN** | In [layers.py#L400-L456](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L400-L456) steht `@torch.compiler.disable` für `_sparse_embedding` **in der `for t_idx`-Schleife** $\implies$ `num_tables=4` erzeugt **8 TorchDynamo-Graph-Breaks pro Forward!** Wenn Multi-Table, dann **1 vektorisierter Gather** ohne `TDQKR`/`SiLU`-Value-FFN. |
| **`CoLA` (auf `mid_500m`)** | **HART TESTEN / EVTL. STREICHEN** | `mid_500m` hat nur **`76,3M` Non-Emb-Backbone-Params**. `CoLA-SwiGLU` macht aus 2 großen GEMMs **6 schmale GEMMs** (Bandbreiten-Gift auf 288 GB/s) + `SiLU`-Todesfalle. In `minotaur_exp` war Dense `0b` schneller UND besser als CoLA `2a`! Auf 16 GB habt ihr **13 GB frei** — testet `Dense-SwiGLU` (~130–180M) zwingend 1:1 gegen `CoLA`! |

### 3.2 Physikalischer Wallclock-Beweis: Eure `36–48 h` sind falsch gerechnet

- Euer `mid_500m` Stage 2 lief real mit **`8.180 Tok/s`** (= `737M` Tokens in `20,5 h`, davon `246M` im winzigen 33M-Stage-1).
- `3B–4B` Tokens in `36–48 h` erfordern **`17.360 – 30.860 Tok/s` dauerhaft**.
- Nach Fixes (`SwiGLU`, ungedrosselte Conv, aktives UltraMem, `32k–49k` CCE, Selective Checkpointing) liegt `mid_500m` bei `~1,1–1,3 GFLOPs/Token`. Bei realistischen **25–35 % MFU** auf 44 TFLOPs (`sm_89` mit Sparse-Gather + CCE + Conv) = **11–15,4 TFLOPs effektiv** liegt die physikalische Obergrenze bei **`11.000 – 14.500 Tok/s`** (ohne `mHC`/`DeltaNet`).
- **Ehrliches Zeitbudget:** `3B` Tokens = **`60–75 Stunden`**, `4B` Tokens = **`80–100 Stunden`** (plus `8–12 h` für die faire Dense-Baseline). Und Gate 1 mit allen geplanten Ablations + Tokenizer + Daten-Download dauert realistisch **3–5 Tage**, nicht 8 Stunden.

---

## Teil 4 — Mathematische & praktische Bruchstellen im Continual-Learning-Design

### 4.1 `UltraMemV2-SMFT`: Vier Bruchstellen in der Praxis
1. **IDF-Zerstörung durch Bias-Balancing:** Wie in Teil 2.3 gezeigt — gleichmäßige Slot-Auslastung vernichtet den IDF-Kontrast.
2. **OOD-Entitäten & Frozen-Key-Kollision auf einem 3B-Token-Modell:** Meta FAIRs SMFT funktionierte, weil ein 1.3B+-Modell auf hunderten Milliarden Tokens bereits feinkörnige semantische Key-Buckets gebildet hatte. Auf einem `127M`-Backbone mit `3B` Tokens fallen neue Entitäten auf grobe generische Nachbar-Slots (hohe $\text{DF}_{\text{bg}}$). Entweder maskiert SMFT genau die Slots mit hohem Softmax-Gewicht weg (kein Lernen), oder es überschreibt generische Nachbarn (Kollision).
3. **Zero-WD Sparse SGD $\implies$ Value-Norm-Explosion:** Ohne Norm-Schranke wächst $\|v_i\|_2$ nach 10–20 SGD-Steps auf einem neuen Fakt auf das `10×–50×` der Nachbar-Slots. Wird Slot $i$ später bei einem verwandten Prompt auch nur mit Softmax-Gewicht `0.02` mitgezogen, dominiert $0.02 \cdot v_i$ die gesamte Residual-Addition $\implies$ **verdecktes Forgetting ohne andere Slots anzufassen!** **Pflicht-Fix:** Harte L2-Max-Norm-Projektion pro Value-Row nach jedem CL-Step.
4. **BF16-Underflow bei Sparse SGD:** Bei `Pure-BF16` ist der ULP bei `0.5` bereits `0.0039`. Kleine Sparse-SGD-Updates (`lr * w_i * grad ~ 1e-5`) runden ohne FP32-Delta-Puffer auf den aktiven Episodic-Slots zu **exakt `0`** ab.

### 4.2 Conflict-Detection & Episodic Side-Table: Das ungelöste Oracle-Problem
Eure Trigger-Regel (Zeile 143: *„hohe Cosine-Key-Ähnlichkeit + hoher Loss = Konflikt“*) scheitert fundamental ohne externes Oracle:
- **False Positives:** *„Der CEO von Apple besuchte gestern München“* hat **hohe Key-Ähnlichkeit** zum „CEO von Apple“-Slot **und hohen Loss** (unerwartete Stadt) $\implies$ euer Detektor zerstört/dämpft den völlig wahren Basis-Slot *„Tim Cook“*!
- **False Negatives:** *„Seit März führt Jane Doe den iPhone-Konzern“* hat niedrige Key-Ähnlichkeit $\implies$ Konflikt unerkannt, alter Fakt feuert weiter.
- **Superposition & Paraphrase-Versagen:** Ein Memory-Slot trägt per Superposition Dutzende Fakten. Ihn global zu dämpfen löscht Unbeteiligtes; ihn per Side-Table-Router (`LOKA`/`WISE`) nur am Konflikt-Key zu überstimmen erfordert Paraphrase-Generalisierung (*„Wer leitet Firma A?“* vs. *„CEO of A:“*), wofür euer Design **null Trainingsmechanismus** hat $\implies$ reines Surface-String-Overfitting.
- **Surprise-Bandpass-Filter (Zeile 142/166) ist Handwaving:** Ein Verlust-Schwellwert kann prinzipiell keinen neuen Eigennamen (*„Kanzler Merz“*, hoher Loss) von einem Tippfehler oder Hash (ebenfalls hoher Loss) trennen.

### 4.3 Run-2 Multi-Hop Memory Looping (`MQuAKE`) — Der „Clou“ hat 4 fatale Löcher
1. **`tbptt_k = 1` ([run2.py#L283-L295](file:///home/henry/Documents/Henry/minotaur/minotaur_models/run2.py#L283-L295)) macht Multi-Hop-Training mathematisch unmöglich:**
   - Alle Loops `0..R-2` laufen in `with torch.no_grad()` und werden mit `.detach()` abgetrennt. Loop 0 (Hop 1) erhält **exakt `0` Gradient** aus Loop 1 (Hop 2)! Das Modell kann niemals lernen, in Loop 0 gezielt Zwischenwissen für Loop 1 abzurufen.
2. **Stiller `MoR + ShortConv`-Bug in [run2.py#L251-L257](file:///home/henry/Documents/Henry/minotaur/minotaur_models/run2.py#L251-L257):**
   - `MoR` packt 35 % nicht-benachbarte Tokens in ein dichtes `h_sub` und jagt es durch `self.core` — inklusive `DoubleGatedShortConv (k=7)`! **Token #12 und Token #87 werden plötzlich mit einer 7-Token-Faltung vermischt, als wären sie direkte Nachbarwörter**, während 65 % der Entitäts-Tokens für die Attention gelöscht sind! (In `minotaur_exp/model/blocks.py#L387` war Conv immerhin für volle Sequenz abgefangen — beim Port nach `minotaur_models/run2.py` habt ihr das kaputtgemacht!)
3. **Output-Raum $\neq$ Query-Raum (der tiefste Denkfehler):**
   - SMFT trainiert den editierten Fakt (*„CEO von X = B“*) über Cross-Entropy auf das Output-Token `B` (`lm_head`-Unembedding-Raum). Das liefert in Loop 0 eine Ausgabe-Richtung `lm_head[B]`, **nicht** den internen Layer-7-Input-Hidden-State, den das Wort `B` im Prompt erzeugt hätte! `q_proj(h^(1))` verfehlt den UltraMem-Key für Hop 2 (*„B geboren in…“*) komplett. Explizites `<think>`-CoT im Token-Raum ist hier strukturell um Größenordnungen überlegen.
4. **Empirisch null Basis:** Alle Run-2-Experimente (`5a/5b/6a/6b`) waren flach (`R=1..8` identisch). Und ein 3B-Token-Modell kennt auf echtem `MQuAKE` **< 5 % der Basis-Wikidata-2-Hop-Fakten** überhaupt — es gibt fast nichts, worauf man Ripple-Edits messen könnte.

### 4.4 `SDFT`, `RLVR` & `Verified Sleep` auf `mid_500m`
- **ICL-Henne-Ei-Falle:** Ein `127M`-Backbone nach `3–4B` Tokens besitzt kein rauscharmes Few-Shot-ICL für `CaseReportBench` oder deutsche Stilistik (selbst `Qwen2.5-0.5B` nach **18 Billionen Tokens** hat fragiles ICL). Reverse KL (`SDFT`) auf einem schwachen Teacher kollabiert sofort in Mode-Collapse.
- **Kein KV-Cache vorhanden:** Weder [layers.py#L690-L707](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L690-L707) noch [run2.py#L365-L391](file:///home/henry/Documents/Henry/minotaur/minotaur_models/run2.py#L365-L391) haben einen KV-Cache! Autoregressive `SDFT`/`GRPO`-Rollouts über 256–512 Tokens wären $O(T^2)$-Zeitlupen — und bei `0 % pass@8` auf `GSM8K`/`BFCLv4` liefert GRPO exakt **Null-Gradient**.

---

## Teil 5 — Datenbudget (`1.5B–2B × 2`), Tokenizer & der `LFM2`-Vergleich

1. **`LFM2-700M` / `LFM2.5-350M` als Zielvergleich ist Realitätsverweigerung:**
   - `LFM2` sah **~10 Billionen (10T)** Tokens, `LFM2.5` **~28 Billionen (28T)** Tokens (+ Distillation + massives Post-Training).
   - Euer Budget ist **`3–4 Milliarden (0,003–0,004T)`** Tokens = **2.500× bis 7.000× weniger Daten**.
   - Data-Curation bringt `2×–4×`, nicht `2.500×`. Auf `GPQA`, `MMLU-Pro`, `τ²-Bench`, `BFCLv4`, `IFBench`, `Multi-IF` und `CaseReportBench` landet euer `mid_500m` nahe Zufallsniveau. Streicht diese Benchmarks sofort aus der `mid_500m`-PoC-Zieldefinition!
2. **`1,5–2B × 2 Epochen` ist bei UltraMem schädlich und unnötig:**
   - *Muennighoff et al.* greift, wenn keine frischen Daten mehr existieren. `ClimbMix` (400B+) und `FineWeb2-HQ DE` (10B+) sind praktisch unendlich; `3B` unique `uint16` brauchen nur **`6 GB` SSD** (vs. `3 GB`).
   - Eine riesige `300–400M`-UltraMem-Tabelle **overfittet** 2 Epochen über 1,5B Tokens deutlich stärker als 1 Epoche über **3B frische Tokens**.
3. **`PleIAs/common_corpus` (7 % DE) streichen:**
   - Enthält auf Deutsch massenhaft historisches 18./19.-Jh.-OCR (*„daß“, „bey“, „Thür“*, Scan-Fehler) — Gift für modernes Deutsch und den BPE-Tokenizer bei kleinem DE-Budget.
   - Das Pitch-Argument „EU-AI-Act-sauber“ für 7 % des Korpus ist absurd, wenn die übrigen 93 % aus Web/PDF/Code kommen. Nehmt **`FineWeb2-HQ DE` + `Wikipedia DE`**.
4. **`49.152`-Vocab ist für `mid_500m` zu groß $\to$ `32.768` nehmen:**
   - `49.152 × 1024 = 50,3M` Params = **40 % des Backbones**; bei 3B Tokens bleiben tausende hintere Tokens untertrainiert. Ein sauberer **`32.768` EN+DE+Code+Math Byte-Level-BPE** liefert besseren BPB, spart **33 % CCE-Head-FLOPs** und passt in `uint16`. Nicht „in 5 Min“ blind zusammenklicken, sondern auf 1–2 GB repräsentativem Mix trainieren und Fertility (`bytes/token`) getrennt für EN, DE, Python, JSON und Mathe testen!
5. **`SYNTH`-Cooldown zurückstellen:**
   - Lange `<think>`-Traces in den letzten 15 % auf ein 3B-Token-Modell zu kippen, drückt die allgemeine Perplexität, ohne dass ein `127M`-Backbone stabile CoTs tragen kann. Im Cooldown lieber auf **sauberes `FineMath` + `Stack-Edu` + `Wiki/FinePDFs`** hochgewichten.

---

## Teil 6 — Pitch- & Datacenter-Grant-Realitätscheck

Was ein kritischer ML-Gutachter (EuroHPC, AI Factory, Deep-Tech-VC) in den ersten 90 Sekunden zerreißt:
1. **Kitchen-Sink-Red-Flag:** 15–20 Frontier-Ideen gleichzeitig auf einer einzelnen Consumer-GPU zu stapeln wirkt unseriös — besonders, wenn im letzten Run 70 % der MLPs still tot waren. Gutachter finanzieren **1–2 unbestreitbar bewiesene Hebel**, keine Feature-Liste.
2. **Iso-FLOP allein ist eine Nebelkerze:** Dass `527M` Total-Params (`127M` aktiv + `400M` UltraMem) eine `127M` Dense-Baseline bei Iso-FLOP schlagen, beweist nur das Offensichtliche (jedes Standard-MoE schafft das). **Die Killer-Frage lautet:** *Schlagt ihr eine sauber getunte Standard-Llama-3-Dense-Baseline (FA-2 + Muon, ohne CoLA/LOMO-Bremse) bei **Iso-Wallclock (gleiche GPU-Stunden auf derselben 4060 Ti)** — und wo steht ihr gegen ein **Iso-Param-MoE**?*
3. **Der LFM2- & 7 %-EU-AI-Act-Bluff:** Beide Behauptungen fallen im ersten technischen Q&A sofort in sich zusammen.

### Wie der Pitch stattdessen UNZERSTÖRBAR wird (2 klare Säulen)
- **Säule 1 — Effizienz & Skalierbarkeit (Pre-Training):**
  3-Wege-Vergleich bei **Iso-Wallclock UND Iso-FLOP** (identischer `32k` EN+DE-Tokenizer, identische `3B` frische Tokens, getrennte EN/DE/Code/Math Val-BPBs + sinnvolle 3B-Zero-Shot-Likelihood-Benchmarks wie `HellaSwag`, `PIQA`, `ARC-Easy`, `WinoGrande`, DE-Eval):
  1. *Standard Dense Llama-Style Baseline* (Muon, FA-2)
  2. *Minotaur-Backbone ohne UltraMem* (beweist isoliert, ob Hybrid/CoLA überhaupt gewinnt)
  3. *Minotaur + repariertes UltraMemV2* (beweist isoliert den Memory-Hebel — inkl. ehrlicher RAM-Kosten!)
- **Säule 2 — Die eigentliche Killer-Ablation (Continual Learning):**
  Ein **knallharter, reproduzierbarer 50–100-Step Sequential-Update-Benchmark** (EN+DE Fakten + Domänen-Shift):
  - `Full-FT (AdamW)` vs. `Full-FT (SGD)` vs. `LoRA (r=16/64)` vs. `UltraMemV2 (naiv)` vs. **`UltraMemV2-SMFT (TF-IDF + L2-Row-Max-Norm + FP32-Delta-Sparse-SGD)`**
  - Vier harte Kurven über alle 100 Updates: **(a) New-Fact Retention**, **(b) Old-Fact BWT**, **(c) EN+DE Basis-BPB-Drift**, **(d) Plasticity (Step 1 vs. Step 100)**.
  - **Souveränität ehrlich begründen:** 100 % From-Scratch, reproduzierbare EN+DE-Pipeline, dokumentierte Daten-Provenienz (EU-AI-Act-Transparenz) und Open-Weight-Nachvollziehbarkeit — ohne „7 % Common Corpus“-Feigenblatt.

---

## Teil 7 — Gnadenloser Reset-Plan: Streichen, Vereinfachen, Zuerst Testen

### 1. SOFORT STREICHEN
- `mHC` (4 Streams + Sinkhorn)
- `Gated DeltaNet` (für `mid_500m` / 1k–8k Kontext)
- `QK-Clip` (redundant zu `QK-Norm`, inkompatibel mit FA-2)
- `NorMuon` und `Value Residual`
- `LOMO` auf `mid_500m` (spart bei `ga > 1` 0 MB, bricht Global-Norm-Clipping)
- `Self-Growth` auf `mid_500m` (schlechter BPB, State-Reset, Baseline-Confounds)
- `TDQKR` + `SiLU`-Value-FFN (erst simples L2-PKM zum Siegen bringen!)
- `PleIAs/common_corpus` DE & `2 Epochen` Wiederholung (stattdessen `1 Epoche × 3B` frische Tokens)
- `SDFT`, `Verified Sleep`, `RLVR`, `LOKA/WISE Conflict-Detection ohne Oracle`, `MQuAKE Multi-Hop Looping` aus Gate 2/3
- `LFM2-700M` / `GPQA` / `τ²-Bench` / `BFCLv4` / `CaseReportBench` als `mid_500m`-Ziele

### 2. RADIKAL VEREINFACHEN (Pflicht-Code-Fixes vor Test 1)
1. **Backbone:** `CoLALinear`-`SiLU` entfernen! Standard-**`SwiGLU`** und ungedrosselte `DoubleGatedShortConv.in_proj`. `CoLA` nur noch als optionale lineare Faktorisierung **ohne** verstecktes `SiLU` (oder komplett raus auf `mid_500m`, falls Dense in Test 1 gewinnt). Doppelte `res_scale` in [layers.py#L617](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L617) fixen.
2. **Optimizer:** Normales FP32-Momentum **`Muon`** (auf `mid_500m` braucht ihr bei 16 GB VRAM nicht mal 8-bit Quantisierung!) mit sauberem spektralem muP $\sqrt{d_{\text{out}}/d_{\text{in}}}$ **ohne** `max(1.0)`-Clamp + `CWD = 0.1` + optional `Polar Express` (oder Moonlight mit `lr = 3e-4`, strikt getrennt!) + echtes globales `clip_grad_norm_with_sparse(1.0)` + `AdamW` für 1D/Emb/Keys.
3. **UltraMemV2:** `L2/RMS-Norm` auf `q1, q2, keys1, keys2` + lernbare Temperatur $\tau$ + **`keys_sqrt = 256`** + **`2–4` Tables in EINEM vektorisierten `_sparse_embedding`-Call** (1 statt 8 Graph-Breaks!) + 5–10× höhere LR auf `values` + mildes Key-Dropout nur in den ersten 5 % der Steps + `ModelEMA` auf Keys abstellen (oder konsistent halten). **Kein** aggressives DeepSeek-V3-Bias-Balancing!
4. **Daten & Logging:** **`32.768`** EN+DE+Code+Math Byte-Level-BPE (`uint16`), deterministische Epochen-Permutation (ohne Zurücklegen), **getrennte Val-BPB-Logs für EN, DE, Code und Math** in [train.py](file:///home/henry/Documents/Henry/minotaur/minotaur_models/train.py), plus Live-Logging von `dead_layer_ratio` (inkl. `SiLU`-Negativ-Check) und `ultramem_utilization` über 1M Tokens.
5. **Batch Size:** `batch_size = 8, grad_accum = 4` (`32.768` Tok/Step) — reale `tok/s` messen, bevor Gesamtstunden geplant werden.

### 3. EXAKTE TEST-REIHENFOLGE (Strikte Gates ohne Selbstbetrug)

| Gate | Zeitbudget | Was exakt getestet wird | Unverhandelbares `GO / NO-GO`-Kriterium |
| :--- | :---: | :--- | :--- |
| **R0: Clean-Backbone & `CoLA` vs. `Dense`** | `2–3 h` | 3 Runs auf `proxy_150m` (`bs=8, ga=4`, ohne LOMO/Growth, gefixter Muon, gleiches 1h-Budget): **(a) Standard Dense Llama-3-Style**, **(b) Dense LFM3-Hybrid**, **(c) Reparierter CoLA-Hybrid** | **`0/16` tote MLPs & Mixer**, max. Gewichtsnorm stabil (`< 3×` Init). **Nur der Gewinner nach Val-BPB bei Iso-Wallclock überlebt** — schlägt Dense CoLA, fliegt CoLA raus! |
| **R1: UltraMemV2-Beweis (Iso-Wallclock!)** | `2 h` | Gewinner aus `R0` **mit vs. ohne** vereinfachtem `UltraMemV2` (`L2-Keys + tau + keys_sqrt=256 + 1 Gather`) bei identischem Wanduhr-Budget | Natürliche Zipf-Utilization (**`>40–70 %` über 1M Tokens**, Top-1000 `< 30 %`) **UND erstmals klar besserer Val-BPB pro Stunde als ohne UltraMem!** (Wenn nicht: UltraMem erst fixen, nicht weiterbauen!) |
| **R2: Früher SMFT-Machbarkeitstest** | `3 h` | Auf dem `R1`-Checkpoint: **50 sequenzielle Fakten-Updates** (`Full-FT` vs. `LoRA` vs. `UltraMemV2 naiv` vs. `UltraMemV2-SMFT + L2-Row-Max-Norm + FP32-Delta-SGD`) | `SMFT` muss bei vergleichbarer New-Fact-Accuracy klar besseres **BWT** und **drastisch weniger Val-BPB-Drift** als `LoRA` erreichen. Wenn das hier scheitert, spart ihr euch 2 Wochen Arbeit! |
| **R3: `32k` Tokenizer + `mid_500m` PoC + Dense-Baseline** | `~70–85 h` *(resumable)* | `3B` frische EN+DE+Code+Math Tokens (`1 Epoche`, `6 GB uint16`), `mid_500m` (`R1`-Sieger) **+** komplette **Iso-Wallclock & Iso-FLOP Standard-Dense-Baseline** | Reproduzierbarer Sieg über Dense auf **EN-BPB, DE-BPB, Code-BPB, Math-BPB** & Zero-Shot-Likelihood-Tasks + voller **100-Step-CL-Benchmark** für den Pitch. |
| **R4 (Optional, ganz am Ende): Run 2 Looping** | `4–6 h` | Erst nach Fix von (a) `tbptt_k >= 2`, (b) `MoR+Conv`-Bug in [run2.py#L252](file:///home/henry/Documents/Henry/minotaur/minotaur_models/run2.py#L252) und (c) geleakten/kaputten Reasoning-Probes (saubere Multi-Step-Tasks ohne Overlap) | Nachweis von echtem **`R=4 > R=1`** auf sauberen Holdout-Tasks. Erst danach überhaupt über Multi-Hop-Memory nachdenken! |
