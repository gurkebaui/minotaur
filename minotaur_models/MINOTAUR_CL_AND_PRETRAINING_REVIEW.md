# Minotaur — Komplettes Architektur-, Pre-Training- & Continual-Learning-Review

**Projektkontext:**
**Minotaur** ist ein 100 % From-Scratch entwickeltes zweisprachiges (**EN + DE**) Reasoning-LLM auf Basis von `CoLA` + `LFM3 Tri-Hybrid` + `UltraMemV2` + `Run-2 Huginn Sandwich Looped Core` + `muP` + `Muon 8-bit` + `LOMO`.
- **Hardware-Constraint:** Alles wird auf **1× NVIDIA RTX 4060 Ti 16 GB (`sm_89`)** entwickelt und validiert (über Feature-Flags 1:1 skalierbar auf `H100 sm_90`).
- **Strategische Doppel-Mission:** (1) Ein harter, pitchensfähiger **Effizienz- & Souveränitäts-Proof-of-Concept** (europäische Alternative / Datacenter-Grant-Pitch mit fairen Iso-FLOP-Baselines) und (2) **echtes Continual Learning**, das Mid-Training verkürzt und Post-Training neu strukturiert.
- **Ziel-Benchmarks (`mid_500m` als PoC vor `target_3b`):** Vergleich gegen **LFM2-700M / LFM2.5-350M** mit Fokus auf `IFEval`, `IFBench`, `Multi-IF`, `GSM8K`, `BFCLv3/v4`, `τ²-Bench`, `CaseReportBench` (sowie `GPQA` / `MMLU-Pro`).
- **Dieses Dokument** bündelt alle 7 bereits getroffenen `/grill-me`-Entscheidungen (Teil 0), die vollständigen Recherche- & Forensik-Dossiers (Teile 1–3) sowie die konkrete Angriffs-Checkliste für ein externes Second-Model-Review (Teil 4).

---

## Teil 0 — Festgezurrte Entscheidungen aus dem `/grill-me`-Review

1. **Pre-Training-Scope vor dem nächsten `mid_500m`-Run:**
   **Gate 0 Fixes sofort + gezieltes Gate 1 A/B (~8 h gesamt)** auf `proxy_150m` — nur was seinen eigenen A/B-Test gewinnt, kommt in den Haupt-Build.
2. **Tokenizer:**
   Eigener **`49.152`-Vocab EN+DE+Code+Math BPE-Tokenizer** (100 % From Scratch in ~5 Min trainiert, Single-Digit-Splitting für Mathe, reservierte `<|think|>` / Tool- / Chat-Special-Tokens, `0 %` CCE-Overhead gegenüber GPT-2 `50.304`, ermöglicht **`uint16`**-Token-Caches).
3. **MLP- / CoLA-Fix & Optimizer:**
   Abschaffung von `SiLU -> ReLU² -> SiLU` (14/20 tote MLPs) → sauberes **`CoLA-SwiGLU`** (+ 30-Min Gate-0-Gegencheck gegen `CoLA-LeakyReLU²`), ungedrosselter `DoubleGatedShortConv.in_proj` + **`Muon v2`** (Moonlight RMS-Scale + `Cautious Weight Decay 0.1` + `Polar Express` + `NorMuon` + `QK-Clip`).
4. **`UltraMemV2-CL`-Aufteilung:**
   Reparatur der `99,4 %` toten Slots (L2-Key-Norm + DeepSeek-V3-style Auxiliary-Loss-Free Bias-Balancing + TDQKR) mit **4 Tables (`~300M–400M` Memory-Params auf `mid_500m`)** inkl. expliziter **Episodic/Side-Table-Reserve** für SMFT & Conflict-Overwrite (später per Growth erweiterbar).
5. **Gate-1-Architektur-Kandidaten:**
   **`Gated DeltaNet` (vs. SWA)** + **`mHC` / `Value-Residual`** (+ `Batch 32k–65k` & `Best-Fit Packing`); **`Engram`** vorerst gestrichen (um Komplexität zu sparen).
6. **Gate-2 Continual-Learning-Proof:**
   Isolierter Vergleich von **`SMFT` (TF-IDF + Zero-WD Sparse SGD)** + **Conflict-Overwrite (Episodic Side-Table)** + **Run-2 Multi-Hop (`UltraMemV2` in Loops `r >= 1`)** gegen Full-FT & LoRA; **`Verified Sleep` / `SDFT`** erst nach dem vollen `mid_500m`-Run (wenn In-Context Learning stark genug ist).
7. **Gate-3 Budget & Pitch-Baseline:**
   **`1.5B–2B` eindeutige Ultra-Dense EN+DE Tokens** (`uint16`, `3–4 GB` SSD), **2 Epochen (`3B–4B` Trainings-Tokens, ~36–48 h resumable)** + **faire Iso-FLOP Standard-Dense-Baseline** (`proxy_150m` 2–4 h & `mid_500m`-Slice 6–8 h) für den Datacenter-Pitch.

---

## Teil 1 — Continual Learning für LLMs (2023–2026): Tiefenrecherche, Mechanismen & Skeptische Fehleranalyse

Dieses Dossier fasst den aktuellen Forschungsstand zum **Continual Learning (CL)** bei Large Language Models (2023–2026) zusammen – bewusst skeptisch, mechanistisch und fokussiert auf die Frage, welche Konzepte auf begrenzter Hardware (`1× RTX 4060 Ti 16 GB`, skalierbar auf `H100`) und mit der Minotaur-Architektur (`CoLA` + `LFM3 Tri-Hybrid` + `UltraMemV2` + `Run-2 Looped Core`) tatsächlich funktionieren – und wo die versteckten Todesfallen liegen.

---

### 1. Das eigentliche Problem: Das Quadrilemma des Continual Learning

Wer Continual Learning nur als „Catastrophic Forgetting vermeiden“ definiert, greift zu kurz. In der Praxis kämpfen kontinuierlich lernende LLMs gegen **vier gekoppelte Fehlerquellen** gleichzeitig:

1. **Stabilität (Catastrophic Forgetting):**
   Globale Gradienten-Updates überlappen mit bestehenden Repräsentationen und überschreiben alte Fakten, Sprachregister, Instruction-Following oder Sicherheits-Guardrails.
2. **Plastizität (Loss of Plasticity — Dohare, Sutton et al., *Nature* 2024):**
   Selbst *ohne* Blick auf alte Aufgaben verlieren tiefe Netze über lange, nicht-stationäre Trainingsströme die Fähigkeit, **überhaupt noch Neues zu lernen**. Haupttreiber sind:
   - **Dormant / Dead Neurons** (besonders bei $\text{ReLU}$ und $\text{ReLU}^2$: Einheiten fallen dauerhaft $\le 0 \implies$ Gradient $= 0$),
   - **unkontrolliertes Wachstum der Gewichtsnormen**,
   - **Rang-Kollaps** und schlecht konditionierte Verlustlandschaften.
   *Gegenmaßnahme aus Dohare et al.:* **Continual Backprop (CBP)** – kontinuierliche, selektive Re-Initialisierung inaktiver Einheiten + strikte Norm-Begrenzung.
3. **Multi-Hop-Konsistenz & widersprüchliches Überschreiben:**
   Additives Lernen („Fakt $X$ kommt neu hinzu“) ist relativ leicht. Der eigentliche Endgegner sind:
   - **widersprüchliche Updates** („CEO von Firma A war X, ist jetzt Y“), und
   - **Multi-Hop-Inferenz** (`MQuAKE`, `RippleEdits`): Wenn sich Fakt $A \to B$ ändert, müssen auch alle abgeleiteten Schlussfolgerungen $A \to B \to C$ konsistent mitkippen – statt den neuen Fakt isoliert auswendig zu lernen und zwei Hops später mit dem alten Weltwissen zu widersprechen.
4. **Routing-Stabilität & Kapazitätsmanagement („Was kommt wann rein, was wird überschrieben, was fliegt wann raus?“):**
   Endlicher Speicher verlangt explizite Lebenszyklus-Regeln für **Write**, **Overwrite/Update**, **Consolidation** und **Eviction/Recycling**, ohne dass sich Key-Räume oder Router-Entscheidungsgrenzen (*Routing Drift*) verschieben.

---

### 2. Taxonomie der 6 ernsthaften CL-Schulen (2023–2026)

#### Schule A: Räumliche / Lokale Isolierung in Sparse Parametric Memory

Grundidee: Statt Wissen dicht in allen FFN-Gewichten zu verschmieren, wird deklaratives Wissen in **extrem große, spärliche Key-Value-Tabellen** ausgelagert, sodass jedes Update nur einen winzigen Bruchteil der Parameter berührt.

- **Memory Layers at Scale (Meta FAIR, Dez 2024) & UltraMem / UltraMemV2 (ByteDance Seed, 2024/2025):**
  - *PKM / Memory Layers:* Produkt-Schlüssel-Lookup über riesige Value-Tabellen ohne Erhöhung der FLOPs pro Token.
  - *UltraMemV2:* Verbessert PKM u. a. durch **Tucker Decomposed Query-Key Retrieval (TDQKR)** mit Faktorisierung der Gitter-Scores über einen lernbaren Tucker-Core $\mathcal{C} \in \mathbb{R}^{r \times r}$:
    $$S_{\text{grid}} = \mathbf{S}_{\text{row}} \cdot \mathcal{C} \cdot \mathbf{S}_{\text{col}}^\top$$
    sowie **Implicit Value Expansion (IVE)**, **LayerNorm** auf Queries/Keys für stabile Top-$k$-Scores und **$\text{SiLU}$-gegated Value-FFN-Verarbeitung**.
- **SMFT — *Continual Learning via Sparse Memory Finetuning* (Meta FAIR & UC Berkeley, Okt 2025):**
  - *Problem:* Auch in Memory Layers führt naives Updaten *aller* aktivierten Slots zu Forgetting, weil viele Slots generisches Pre-Training-Wissen tragen.
  - *Lösung (task-agnostische TF-IDF-Slot-Selektion):* Jeder Memory-Slot $i \in \mathcal{M}$ wird wie ein Term behandelt. Gegen einen festen Referenz-Hintergrundkorpus $\mathcal{B}$ (z. B. 1.000 zufällige Pre-Training-Batches) wird pro neuem Batch berechnet:
    $$\text{TF-IDF}(i) = \left(\frac{c(i)}{\sum_{j \in \mathcal{M}} c(j)}\right) \cdot \log\left(\frac{|\mathcal{B}| + 1}{\sum_{b \in \mathcal{B}} \mathbb{I}(c_b(i) > 0)} + 1\right)$$
    wobei $c(i)$ die Zugriffshäufigkeit im aktuellen Batch und $\sum_{b \in \mathcal{B}} \mathbb{I}(c_b(i) > 0)$ die Document Frequency im Pre-Training-Korpus ist.
  - *Gradient Routing:* Im Forward tragen alle Top-$k$-Slots bei, im Backward erhalten **nur die Top-$t$ Slots mit höchstem TF-IDF** Gradienten; der Rest (inkl. Backbone) wird per Detach-Maske eingefroren:
    ```python
    mem = mem * mask + mem.detach() - (mem * mask).detach()
    ```
  - *Empirie (NaturalQuestions):* Performance-Verlust auf alten Fakten nach sequenzieller Fakten-Aufnahme: Full-FT **`-89%`**, LoRA **`-71%`**, **SMFT nur `-11%`**.
  - **Das Optimizer-Paradoxon (SMFT 2025):** Standard-`AdamW` / `Adafactor` verschlechtern spärliches CL massiv, weil historische zweite Momente ($v_t$) und globales Weight Decay neue Spuren sofort verzerren oder wegschrumpfen. **Lokalisiertes SGD** (ohne Weight Decay auf selten genutzte/neue Slots) funktioniert im CL-Betrieb deutlich sauberer als AdamW.
- **WISE (NeurIPS 2024), GRACE, LOKA & Larimar:**
  - *WISE* formuliert das **„Impossible Triangle“** des lifelong Editing (**Reliability**, **Generalization**, **Locality**) und trennt in *Main Memory* (Basiswissen) + *Side Memory* (Edits) mit gelerntem Router und *Knowledge Sharding*.
  - *LOKA* adressiert widersprüchliche Updates (Unlearning + New Learning ziehen Gradienten gegeneinander) durch isolierte Update-Memory-Units und einen Inferenz-Router, der veraltete Pfade stummschaltet.
  - *Larimar* (IBM) nutzt ein externes/episodisches Kronecker-/Gaussian-Memory mit expliziten One-Shot-Operationen (**Write**, **Read**, **Erase**) für gezieltes selektives Vergessen.

#### Schule B: Temporale Isolierung & Mehrskaliges Lernen (Multi-Timescale / Fast Weights / TTT)

Grundidee: Nicht nur *räumlich* isolieren, sondern Updates auf **unterschiedliche Zeitskalen** verteilen – von token-weisen Fast Weights bis zu extrem langsamen Kortex-Gewichten.

- **Nested Learning & HOPE (Google Research, Behrouz et al., NeurIPS):**
  - Begreift ein Modell als Hierarchie verschachtelter Optimierungsprobleme mit eigenen Kontextflüssen und Update-Frequenzen.
  - Ersetzt die binäre Trennung („flüchtiger KV-Cache vs. eingefrorene Gewichte“) durch ein **Continuum Memory System (CMS)**: Blöcke mit gestaffelten Update-Raten.
  - **HOPE** kombiniert einen selbstmodifizierenden inneren Loop (Delta-Rule-Fast-Memory mit gelernten per-Token Forget-Gates und Inner-Learning-Rates) mit langsameren CMS-Ebenen.
- **Titans & MIRAS (Google Research, 2024–2025):**
  - Trennt Kurzzeit-Attention von einem neuronalen Langzeitgedächtnis (Varianten MAC / MAG / MAL), das zur Testzeit per Gradienten-Schritt aktualisiert wird.
  - **Add/Evict-Kriterium:** Ein **Surprise-Signal** (Gradienten-Mismatch gegenüber dem assoziativen Memory-Loss – nur *Unerwartetes* löst ein Update aus) + **Momentum** + ein **input-abhängiges Forget-Gate** zum Abbau überalterter Zustände.
- **Gated DeltaNet (Yang et al., 2024/2025; eingesetzt in Qwen3-Next & Kimi Linear 3:1 Hybriden):**
  - Lineare Attention mit expliziter **Delta-Rule-Löschung** im rekurrenten Zustand $S_t$:
    $$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top$$
  - Der Term $(I - \beta_t k_t k_t^\top)$ löscht gezielt die alte Assoziation am Key $k_t$, bevor das neue Value $v_t$ geschrieben wird – exakt das richtige Primitive für schnelles, widerspruchsfreies Session-Überschreiben in $O(1)$ pro Token.
- **TTT-E2E (Stanford / NVIDIA / UC Berkeley, Dez 2025) & LaCT (*Large Chunk Test-Time Training*, 2025):**
  - *TTT-E2E* koppelt Sliding-Window-Attention (SWA) mit End-to-End Test-Time-Gradienten-Updates in MLP-Fast-Weights (konstante Latenz, **2.7×** schneller bei 128k, **35×** bei 2M Kontext).
  - *LaCT* löst das GPU-Auslastungsproblem klassischer Token-TTT-Verfahren (`<5%` TFLOPs → **`>70%` TFLOPs**), indem Fast-Weight-Updates über große Chunks (`2k–1M` Tokens) gebündelt werden.

#### Schule C: Konsolidierung, Sleep-Wake & Self-Editing

- ***Language Models Need Sleep* (Google / Cornell, Behrouz et al., Juni 2026):**
  - **Wake-Phase:** Schnelle, transiente Aufnahme neuer Fakten/Kontexte ohne Eingriff in die stabilen Kerngewichte.
  - **Sleep-Phase („Knowledge Seeding“):** Bevor Kurzzeit-Wissen verdrängt (*evicted*) wird, überführt eine **On-Policy Generalized Knowledge Distillation + RL-Imitation** das Wissen in vorallokierte Low-Rank-MoE-/Memory-Slots.
  - **Dreaming-Phase:** Das Modell aktiviert gezielt/zufällig interne Experten bzw. Memory-Pfade, erzeugt eigene Cross-Domain-Rehearsal-Aufgaben, filtert sie gradientenbasiert und festigt Wissen ohne externen Rohdaten-Replay.
- **CLS-ER (*Complementary Learning Systems*):** Dual-EMA aus schnellem (Hippocampus) und langsamem (Neokortex) Modell.
- **SEAL — *Self-Adapting Language Models* (MIT CSAIL, 2025):** Das Modell lernt via RL, selbst strukturierte *Self-Edits* (umformulierte Fakten, synthetische Trainingsbeispiele + Update-Hyperparameter) zu erzeugen und über SFT in Gewichte zu schreiben.

#### Schule D: On-Policy Self-Distillation & RL als impliziter CL-Schutz

- ***RL's Razor: Why Online Reinforcement Learning Forgets Less* (MIT, Shenfeld et al., ICLR/NeurIPS 2025):**
  - **Empirisches Vergessens-Gesetz:** Das Ausmaß an Catastrophic Forgetting korreliert direkt mit der KL-Divergenz zwischen neuem und altem Policy-Verhalten auf der neuen Aufgabe:
    $$\mathbb{E}_{x \sim \tau}\!\left[D_{\text{KL}}(\pi_0 \,\|\, \pi)\right]$$
  - *Kernbefund:* Wenn SFT und On-Policy RL dieselbe Ziel-Accuracy auf Task $B$ erreichen, vergisst **On-Policy RL drastisch weniger**, weil seine Optimierungsdynamik implizit zur **KL-minimalen Lösung** tendiert – während Off-Policy SFT Parameter unnötig weit wegdrückt.
- ***SFT Memorizes, RL Generalizes* (ICML 2025):** SFT lernt Oberflächenmuster auswendig; verifizierbares RL (RLVR) generalisiert auf neue Regelvarianten.
- ***SDFT — Self-Distillation Fine-Tuning* (MIT & ETH Zurich, Jan 2026):**
  - Löst das größte Problem von SFT (Off-Policy-Shift) **ohne externe Reward-Funktion**:
  - Das Modell generiert eigene **On-Policy-Rollouts** $\pi_\theta(y \mid x)$, während eine **demonstration-konditionierte Kopie seiner selbst** $\pi_{\text{teacher}}(y \mid x, d)$ (stabilisiert über EMA) via In-Context Learning als Teacher dient.
  - Optimiert wird **Reverse KL**:
    $$\min_{\theta} \; D_{\text{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{teacher}}(\cdot \mid x, d)\right)$$
  - Verhindert Reasoning-Collapse und erlaubt sequenziellen Skill-Erwerb ohne Reward-Engineering.

#### Schule E: Orthogonale Subräume & Nullraum-Projektion

- ***AlphaEdit* (ICLR 2025 Outstanding Paper):**
  - Projiziert Gewichts-Updates $\Delta W$ in den **Nullraum** der Schlüsselmatrix $K_0$ des zu schützenden Wissens ($P = I - K_0(K_0^\top K_0)^{-1}K_0^\top$), sodass $(W + \Delta W P) K_0 = W K_0$ mathematisch exakt erhalten bleibt.
- ***O-LoRA*, *InfLoRA* & $\text{O}^3$ (Continual Unlearning):**
  - Zwingen neue Low-Rank-Adapter in orthogonale Unterräume zu bisherigen Tasks (oder koppeln sie mit OOD-Detektoren zum sequenziellen Vergessen).

---

### 3. Das Kernproblem: „Was kommt wann rein, was wird überschrieben, was fliegt wann raus?“

Für ein echtes CL-System reicht kein einzelner Trick – jede der vier Speicheroperationen braucht ein **klares mathematisches Signal**:

| Operation | Wann auslösen? (Signal) | Wo schreiben / verändern? | Schutzmechanismus |
| :--- | :--- | :--- | :--- |
| **1. Write (Add)** | Hohe **Surprise** (Excess Loss / Vorhersage-Mismatch) **UND** niedriger Noise-/Spam-Score (Bandpass-Filter!) | Freie bzw. hoch-**TF-IDF** (niedrig-$\text{IDF}_{\text{bg}}$) Slots in **UltraMemV2-CL**; Session-Kontext in **Gated DeltaNet** | Backbone & High-$\text{DF}_{\text{bg}}$-Pretraining-Slots per Detach-Maske eingefroren |
| **2. Update / Overwrite (Conflict)** | Neuer Input widerspricht aktiv abgerufenem Slot (hohe Cosine-Key-Ähnlichkeit + hoher Loss bei altem Value / expliziter Korrektur-Trigger) | **LOKA/WISE-Prinzip:** alter Slot wird am Konflikt-Key gedämpft/maskiert oder per Delta-Rule überschrieben; neuer Fakt in isolierten/gezielten Slot | Kein blindes Zerstören generischer Nachbar-Slots; Konflikt bleibt lokalisiert |
| **3. Consolidate (Fast → Slow)** | Slot/Fakt wurde wiederholt über mehrere Sessions genutzt (hohe `utility_ema`) **oder** Kurzzeit-Kontext läuft voll | **Sleep-Phase:** On-Policy Distillation (**SDFT** / **RLVR**) in Kortex-Adapter oder langsame Memory-Tiers | Nur mit **5 % Real-Anchor-Replay** + **RLVR-Verifikation** (kein blindes Dreaming!) |
| **4. Evict / Unlearn (Forget)** | Niedrige `utility_ema` + hohes Alter (`last_used_step`), geringer $\text{DF}_{\text{bg}}$-Schutzwert, **oder** explizites Unlearning-Signal | Slot-Re-Init (Recycling zu freiem Slot) bzw. Delta-Gate-Decay ($\alpha_t < 1$) im Fast-State | High-$\text{DF}_{\text{bg}}$ Kern-Slots sind *immutable*; bei Sättigung **Self-Growth** (neue Tabelle/Slots) |

---

### 4. Skeptische Kritik: Die 7 Todesfallen der CL-Literatur

Fast alle CL-Papers sehen auf selektierten Mini-Benchmarks glänzend aus und versagen im echten Einsatz. Wer ein System pitcht oder baut, muss diese **7 Todesfallen** kennen:

1. **Multi-Hop- & Ripple-Versagen (`MQuAKE`, `RippleEdits`, *MCircKE* 2026):**
   Lokales Fact-Patching (`AlphaEdit`, `MEMIT`, Standard-`SMFT`) schreibt zwar den einzelnen Fakt in einen Slot, verändert aber **nicht die mehrstufigen Reasoning-Schaltkreise**. Single-Hop-Recall steigt auf 95 %, Multi-Hop-Reasoning bricht ein. *(Unser Minotaur-Gegenentwurf: iteratives Retrieval über Run-2-Loops – siehe Teil 3!)*
2. **Routing Drift & Orphaned Slots:**
   Wenn sich der Backbone oder die Key-Projektionen weiterentwickeln, zeigen alte Queries nicht mehr auf dieselben Memory-Slots (*Orphaned Knowledge*). Friert man die Keys komplett ein, kollidieren völlig neue OOD-Domänen auf alten Keys.
3. **Das Orthogonality Dilemma (`O-LoRA`, `InfLoRA`):**
   Strenge Orthogonalität verhindert zwar Interferenz, blockiert aber **Forward Transfer** (neues Wissen kann altes nicht mehr sinnvoll wiederverwenden) und erschöpft nach $N$ Aufgaben den verfügbaren Unterraum.
4. **Dreaming & Synthetic Rehearsal → Model Collapse:**
   Wenn ein Modell in einer „Sleep/Dreaming“-Phase ohne externe Verifikation auf seinen eigenen generierten Daten weiterlernt, kippt die Verteilung nach 20–100 Zyklen in **Mode Collapse**, Halluzinations-Verstärkung und hohle **Rote Recitation**.
5. **SDFT / ICL-Henne-Ei-Falle bei kleinen Modellen (<1B):**
   `SDFT` (2026) setzt voraus, dass das Modell bereits über starkes **In-Context Learning** verfügt, um als Demonstration-Teacher zu taugen. Ein untertrainiertes 500M-Basismodell mit schwachem ICL erzeugt einen verrauschten Teacher und destilliert Fehler in sich selbst.
6. **Bi-Level Meta-Learning Compute-Explosion (`HOPE`, `TTT-E2E`, `SEAL`):**
   Äußere Meta-Gradienten über innere Update-Loops oder RL-Evaluationen pro einzelnem *Self-Edit* (`SEAL`) vervielfachen VRAM und Wallclock-Zeit auf einer einzelnen `4060 Ti` – und `SEAL` zeigt trotzdem Forgetting nach wenigen sequenziellen Edits.
7. **Die Surprise-Noise-Falle (`Titans`):**
   Hohe Perplexität / hoher Gradient entsteht in echten Datenströmen am häufigsten durch **Tippfehler, Code-Hashes, Spam, Zufallszahlen oder Prompt-Injections**. Wer blind nach Surprise schreibt, vergiftet das Langzeitgedächtnis mit Müll.

---

### 5. Evaluations-Protokoll & Benchmarks für echtes CL

Ein Pitch („Minotaur kann Continual Learning“) ist wertlos ohne harte, standardisierte Metriken:

- **Kernmetriken:**
  - **Backward Transfer (BWT):** $\text{BWT} = \frac{1}{T-1} \sum_{i=1}^{T-1} (R_{i,T} - R_{i,i})$ ($\text{BWT} < 0 =$ Forgetting; Ziel: $\approx 0$ oder $>0$).
  - **Average Accuracy (ACC)** über alle Aufgaben $1 \dots T$ am Ende des Streams.
  - **General Ability / Alignment Delta** (Basis-BPB, `IFEval`, `GSM8K`, Sprachqualität DE/EN nach $N$ Updates).
  - **Dormant-Neuron-Ratio & Gewichtsnorm-Drift** (Plastizitäts-Überwachung nach Dohare et al.).
  - **Multi-Hop Consistency** nach Edits (`MQuAKE` / `RippleEdits`).
- **Pflicht-Benchmarks:**
  1. **`NaturalQuestions` / `TriviaQA` Sequential Stream** (exaktes `SMFT`-Protokoll: Full-FT vs. LoRA vs. `UltraMemV2-SMFT`).
  2. **`TRACE`** (8 sequenzielle Tasks inkl. Code, Mathe, Multilingual, Instruction-Following).
  3. **`StreamBench` & `FreshQA`** (zeitlicher Drift & Streaming-Feedback).
  4. **`MQuAKE` & `RippleEdits`** (Multi-Hop-Propagierung nach Fakten-Edits).
  5. **Eigener 100-Step Sequential Plasticity & Conflict-Overwrite Stress Test** (widersprüchliche Fakten in DE+EN im Wechsel mit Skill-Updates – misst explizit Write, Overwrite, Eviction und Plastizität über 100 Zyklen).

---

## Teil 2 — Forensisches Pre-Training-Audit (`minotaur_models/`) & Radikale, noch ungetestete Verbesserungen

Dieser Teil prüft den aktuellen Pre-Training-Aufbau von Minotaur schonungslos anhand zweier Quellen:
1. der bereits abgeschlossenen Proxy-Experimente in [master_experiment_report.md](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/logs/master_experiment_report.md) und [Experiments.md](file:///home/henry/Documents/Henry/minotaur/Experiments.md),
2. einer **Live-Forensik** direkt auf unseren trainierten Checkpoints (`mid_500m` 20h-Run und `target_3b` 8h-Run) sowie dem Produktionscode in `minotaur_models/`.

**Das wichtigste Ergebnis vorweg:** Unser `mid_500m`-Modell erreichte sein wahres EN-BPB von `1.2996` (`val_loss = 4.1564`), obwohl **70 % der MLPs (14 von 20)** und **99,4 % aller UltraMemV2-Slots** faktisch tot waren. Das Problem ist also nicht „unsere Architektur stößt an Grenzen“, sondern wir haben bisher mit angezogener Handbremse und mehreren stillen Bugs trainiert.

---

### 1. Re-Sync mit `minotaur_exp`: Was empirisch `GO` vs. `NO-GO` ist

Um nichts doppelt vorzuschlagen, was wir auf `proxy_150m` (`RTX 4060 Ti`) bereits widerlegt haben:

| Experiment / Modul | Ergebnis aus [master_experiment_report.md](file:///home/henry/Documents/Henry/minotaur/minotaur_exp/logs/master_experiment_report.md) | Status | Konsequenz für neue Vorschläge |
| :--- | :--- | :---: | :--- |
| **`0b` + `1a` + `2a`** | `FA-2 + Compile + CCE + Packing + Selective Ckpt + QK-Norm + ReLU² + Pure-BF16-SR + 8-bit Muon + CoLA + LFM3` | **`GO`** | Bewährte Basis (`67M` CoLA erreicht fast `150M` Dense-BPB) |
| **`3a` + `3b`** | `UltraMemV2 1:4 + Sparse Row-Adafactor + Self-Growth` (`111.5 MB` Opt für `336M`, `2.09×` Stage-1-Speed) | **`GO`** | Grundidee stark, aber **Routing-Implementierung war kaputt** (s. u.) |
| **`5b` / `6a`** | `Huginn Sandwich + MoR 35% + Modul E4 (YOCO-Conv)` | **`GO`** | Basis für Run 2, braucht Zero-Init `tanh` + RL/Reasoning-Signal |
| **`1b`** | `Ada-FP8 + COAT + APOLLO-Mini` (`Val BPB 1.6139` vs. `0b 1.3057`) | **`NO-GO`** | **Nicht** mehr als Precision-Standard vorschlagen |
| **`2b`** | `65k SuperBPE + MTP k=2` auf `67M`-Proxy (`-31%` Tok/s, `BPB 1.5442` vs. `2a 1.3279`) | **`NO-GO` (Proxy)** | **Kein** 65k-Vocab + 2. CCE-Pass auf kleinem Backbone; Tokenizer $\le 49\text{k}$ halten |
| **`4a`** | `Online Self-JEST + Head-only Rho-1++` (`1.004×` Speedup, `-16%` Overhead) | **`NO-GO`** | Daten-Scoring **offline** vor dem Training, nicht online im Step |
| **`6b`** | `CTM-Light E1+E2+E3` (`-9.5%` Speed, Probes `59.7%` vs. `62.5%`) | **`NO-GO`** | Gestrichen |

---

### 2. Brutales Forensik-Audit der echten Checkpoints (`mid_500m` & `target_3b`)

Eine direkte Inspektion von `mid_500m/checkpoint_final.pt` (200k Steps, `20h 34m`, 16 Validierungs-Batches = `65.536` Tokens) und `target_3b/checkpoint_final.pt` (`8h`) deckt **vier massive, bisher unbemerkte Defekte** auf:

#### Schock-Befund #1: 14 von 20 MLPs + 2 Mixer (inkl. Layer 19 Global Attention!) sind TOT

Gemessene Layer-für-Layer-Diagnostik auf `mid_500m` (`Copy=True` = bei `Self-Growth` duplizierter & genullter Zyklus):

| Layer | Typ | Copy | `\|\|Mix\|\|` | `\|\|MLP\|\|` | `Dead%` ($\text{ReLU}^2=0$) | `Fire%` | `mix_up_N` | `mlp_up_N` | Zustand |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **0** | `conv` | `False` | `5.274` | `62.893` | `0.2%` | `56.1%` | `73.87` | `95.40` | Lebendig |
| **1** | `swa` | `False` | `32.006` | **`0.001`** | **`90.7%`** | `0.5%` | `90.61` | `74.99` | **MLP TOT** |
| **2** | `conv` | `False` | `29.143` | **`0.000`** | **`93.7%`** | `0.1%` | `88.51` | `74.06` | **MLP TOT** |
| **3** | `global_attn` | `False` | `25.208` | **`0.000`** | **`97.1%`** | `0.7%` | `90.44` | `77.21` | **MLP TOT** |
| **4** | `conv` | `True` | `13.284` | **`0.000`** | **`74.7%`** | `12.7%` | `78.11` | `8.04` | **MLP TOT** |
| **5** | `swa` | `True` | `21.427` | **`0.000`** | **`94.8%`** | `0.2%` | `82.23` | `74.21` | **MLP TOT** |
| **6** | `conv` | `True` | `8.026` | **`0.000`** | **`90.2%`** | `1.2%` | `102.55` | `76.06` | **MLP TOT** |
| **7\*** | `global_attn` | `True` | `23.062` | **`0.001`** | **`72.1%`** | `0.5%` | `86.83` | `73.73` | **MLP TOT** (nur UltraMem aktiv) |
| **8** | `conv` | `True` | `0.196` | **`0.000`** | `35.0%` | `36.8%` | `52.39` | `26.95` | **MLP TOT**, Mixer schwach |
| **9** | `swa` | `True` | `26.145` | **`0.000`** | **`91.5%`** | `0.2%` | `87.07` | `74.76` | **MLP TOT** |
| **10** | `conv` | `True` | `15.829` | **`0.000`** | **`98.0%`** | `0.2%` | `65.32` | `72.00` | **MLP TOT** |
| **11** | `global_attn` | `True` | `28.840` | **`0.000`** | **`90.6%`** | `1.2%` | `86.95` | `72.77` | **MLP TOT** |
| **12** | `conv` | `False` | `39.941` | `20.028` | `2.3%` | `43.0%` | `89.12` | `96.30` | Lebendig |
| **13** | `swa` | `False` | `56.644` | `20.182` | `0.0%` | `36.8%` | `93.18` | `102.23` | Lebendig |
| **14** | `conv` | `False` | `58.248` | `36.104` | `0.0%` | `9.6%` | `86.47` | `98.82` | Lebendig |
| **15\*** | `global_attn` | `False` | `174.753` | `162.335` | `0.0%` | `19.2%` | `89.95` | `95.27` | Lebendig |
| **16** | `conv` | `True` | **`0.000`** | **`0.094`** | `78.8%` | `1.3%` | `11.13` | `71.24` | **MIXER & MLP TOT** |
| **17** | `swa` | `True` | `10.193` | **`0.107`** | `81.8%` | `1.5%` | `105.51` | `71.73` | **MLP fast TOT** |
| **18** | `conv` | `True` | `183.271` | **`0.836`** | `29.9%` | `1.5%` | `101.68` | `70.73` | **MLP fast TOT** |
| **19** | `global_attn` | `True` | **`0.000`** | `186.719` | `0.0%` | `48.7%` | `9.12` | `106.72` | **MIXER (Global Attn) TOT** |

Auch im `target_3b`-Checkpoint liegen die Frobenius-Normen von `mix_up_N` und `mlp_up_N` bereits bei **`66.7 – 134.1`**!

**Die 3 exakten Code-Ursachen:**
1. **Fehlende `muP`-Skalierung & zu schwaches Weight Decay in Muon ([optim.py#L345-L347](file:///home/henry/Documents/Henry/minotaur/minotaur_models/optim.py#L345-L347)):**
   `Muon8BitOptimizer.step_single_param` skaliert Muon *nicht* mit `mup_width_scale`, sondern multipliziert mit `aspect = max(1.0, p.shape[0] / p.shape[1]) ** 0.5`. Für schmale `CoLA`-Matrizen (`2048 × 320`) ergibt das `aspect = 2.53` $\implies$ effektive LR `0.0253` pro Step, während `weight_decay = 0.01` viel zu klein ist. Dadurch explodierten die Gewichtsnormen auf **`74–106`** (`8×–12×` über Init!).
2. **Dreifache Nichtlinearität + Bottleneck in `ReLU2MLP` ([layers.py#L215-L233](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L215-L233)):**
   Mit `use_cola=True` verkettet unser Code **`SiLU(down) -> up -> ReLU² -> SiLU(down) -> up`** durch zwei enge `320`-Bottlenecks (und halbiert `mlp_dim // 2`). Ein einziger Muon-Gradienten-Spike (`gn max = 578.7`) drückt `w_in` dauerhaft $\le 0 \implies$ **permanenter Null-Gradient** (exakt das *Loss-of-Plasticity*-Phänomen aus Dohare et al., *Nature* 2024!).
3. **Aggressive `Self-Growth`-Nullung ([model_b.py#L157-L163](file:///home/henry/Documents/Henry/minotaur/minotaur_models/model_b.py#L157-L163)):**
   `grow_to_target` setzt bei `is_new_copy` die Ausgangsprojektionen auf exakt `0` (für volle Identität), kombiniert mit nur 200 Warmup-Steps – bei `L16` und `L19` sind die Mixer danach nie mehr aufgewacht.

#### Schock-Befund #2: Katastrophaler UltraMemV2-Routing-Kollaps (99,4 % tote Slots!)

Live-Messung auf `mid_500m` (`65.536` Val-Tokens $\times$ `top_k=16` = `1.048.576` Lookups pro Layer):

- **Layer 7:** Nur **`3.695` von `589.824` Slots (`0,63 %`)** wurden jemals getroffen!
  - Top-1000 Slots absorbieren **`69,70 %`** aller Zugriffe (`max_single_slot = 3.825`).
  - `keys1_norm`: Mittel `0.209`, **Max `2.056` (`10×` Drift!)**; `keys2_norm`: Mittel `0.296`, **Max `2.494` (`8.4×`)**.
  - `values_row_norm`: Mittel `0.5169` (fast unverändertes Init `0.506`!), Max `7.26`.
- **Layer 15:** Nur **`2.681` von `589.824` Slots (`0,45 %`)** genutzt!
  - Top-1000 Slots absorbieren **`87,58 %`** aller Zugriffe (`max_single_slot = 5.939`).
- **Das Verrückte daran:** Trotz `< 0,6 %` genutzter Slots senkte UltraMemV2 den Val-Loss in der Live-Ablation bereits um **`-0.0647`** (`4.1457` mit vs. `4.2104` ohne)!
- **Auf `target_3b` (8h):** `values_row_norm` Mittel `0.679` (`std=0.014`) vs. Init `0.6788` $\implies$ fast die gesamten `2,4B` UltraMem-Parameter wurden noch gar nicht bewegt, während `keys` bereits `2.5×` auseinanderdriften.

**Code-Ursachen ([layers.py#L406-L460](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L406-L460)):**
Kein QK-Norm / Cosine-Scaling auf `q1, q2, keys1, keys2` (ein großer Key-Vektor gewinnt das Dot-Product für *alle* Tokens: *Rich-Get-Richer*-Kollaps), `num_tables=1` statt Multi-Table, kein Load-Balancing-Bias, kein Tucker-Core (TDQKR) und keine SiLU-Gated Value-Verarbeitung.

#### Befund #3 & #4: Weitere Engpässe im Code

- **Conv-Bottleneck ([layers.py#L245](file:///home/henry/Documents/Henry/minotaur/minotaur_models/layers.py#L245)):** `DoubleGatedShortConv.in_proj` presst `3 * d_model = 3072` (`b_gate, c_gate, x_v`) durch *einen* `CoLA`-Rank-`320`-Flaschenhals (`~10×` Kompression).
- **Winzige Batch-Größe & 82 % brachliegendes VRAM ([configs.py#L151-L152](file:///home/henry/Documents/Henry/minotaur/minotaur_models/configs.py#L151-L152)):** `bs=4, ga=1` (`4.096` Tokens/Step) bei nur `2.87 GB / 16 GB` VRAM. Laut *Moonlight* & *Essential AI* spielt Muon seine Stärke aber gerade bei **größeren Batches** (`32k–131k` Tok/Step) überproportional aus.
- **Tokenizer-Steuer ([configs.py#L100](file:///home/henry/Documents/Henry/minotaur/minotaur_models/configs.py#L100)):** GPT-2 braucht für Deutsch `2.69 bpt` vs. EN `4.61 bpt` (`1,7×` mehr Tokens für denselben deutschen Inhalt!).
- **Data-Sampling & Val-BPB-Bug ([data.py#L187](file:///home/henry/Documents/Henry/minotaur/minotaur_models/data.py#L187), [train.py#L97](file:///home/henry/Documents/Henry/minotaur/minotaur_models/train.py#L97)):** Zufälliges Sampling *mit Zurücklegen* auf harten `seq_len`-Cuts ohne Dokument-Packing (Best-Fit) plus `avg_bpt`-Bug (`1.3864` statt wahrem EN-BPB `1.2996`).

---

### 3. Radikale Pre-Training-Verbesserungen (die wir noch NICHT versucht haben)

#### Kategorie 1: Kritische Reparaturen (Pflicht vor jedem neuen Run)

1. **Muon v2 („Moonlight + NorMuon + Polar Express + Cautious Weight Decay + QK-Clip“):**
   - **Korrekte RMS-Skalierung (Moonlight):** `0.2 * sqrt(max(out, in))` statt ungedämpftem `aspect`-Boost für schmale CoLA-Matrizen + saubere `muP`-Übertragung.
   - **Cautious Weight Decay (CWD, ICLR 2026) bei `wd=0.1`:** Wendet Weight Decay nur auf Koordinaten mit gleichem Vorzeichen wie das Update an $\implies$ hält Gewichtsnormen stabil ohne Gradienten zu bekämpfen.
   - **Polar Express** (GPU-optimierte Minimax-Polynome statt festem Newton-Schulz-5) + **NorMuon** (neuron-weise Adaptivität: **6–15 % weniger Steps** bis zum gleichen Loss).
   - **MuonClip / QK-Clip (Kimi K2):** Reskaliert `Q`/`K`-Projektionen bei drohender Attention-Logit-Explosion direkt nach dem Muon-Step.
2. **Lebendiger CoLA-Backbone ohne Dead-Neuron-Falle:**
   - Abschaffung von `SiLU -> ReLU² -> SiLU`: Stattdessen sauberes **CoLA-SwiGLU** (Gegencheck gegen **CoLA-Leaky-$\text{ReLU}^2$**) + `CoLA`-Faktorisierung *ohne* dritte Nichtlinearität in `w_out` + breitere Projektion für `DoubleGatedShortConv.in_proj`.
   - **Live-Dormant-Neuron-Monitoring** in `metrics.jsonl` (und optional *Continual Backprop* Re-Init für dauerhaft tote Einheiten).
3. **UltraMemV2-CL (Reparatur der 99,4 % toten Slots):**
   - **L2-/RMS-Normalisierung auf `q1, q2, keys1, keys2`** + lernbare Temperatur $\tau$ (eliminiert `10×` Key-Norm-Drift sofort).
   - **Auxiliary-Loss-Free Load Balancing (DeepSeek-V3-Prinzip auf PKM-Keys):** Dynamische Row-/Col-Biases $b_r, b_c$, die nach jedem Step außerhalb des Gradienten um $\pm \gamma$ nachgeregelt werden $\implies$ erzwingt **`>80 %` Slot-Auslastung** *ohne* den Cross-Entropy-Loss zu verzerren.
   - **Multi-Table (`num_tables = 4`) + TDQKR Tucker Core + $\text{SiLU}$-Gated Value-Output** + automatisches **Slot-Utilization-Logging** im Eval.

#### Kategorie 2: Neue Architektur- & System-Hebel (ungetestet in `minotaur_exp`)

4. **`SWA` $\to$ `Gated DeltaNet` im LFM3 Tri-Hybrid (`50 % Conv / 25 % Gated DeltaNet / 25 % Global MLA`):**
   - Ersetzt das starre `256`-Token-Sliding-Window durch einen lernbaren rekurrenten Fast-State mit **Delta-Rule-Erasure** (`S_t = α S_{t-1}(I - β k kᵀ) + β v kᵀ`). Liefert stärkere Long-Range-Kompression im Pre-Training *und* dient direkt als Zeitskala-1-Memory im Continual Learning.
5. **`mHC` (Manifold-Constrained Hyper-Connections, 2–4 Streams via Sinkhorn-Knopp) + `Value Residual` (ResFormer) + `Z-Loss` (`1e-4`):**
   - Löst den Flaschenhals des einfachen $x + F(x)$ Residual-Streams durch doppelt-stochastische Mischmatrizen (ohne Signal-Explosion, ~6 % Overhead, bis zu **1,5–1,8×** schnellere Konvergenz) plus Value-Residuals gegen Representation Collapse.
6. **Kompakter EN+DE+Code-Tokenizer (`49.152` Vocab — KEIN 65k SuperBPE+MTP):**
   - Bleibt unterhalb von GPT-2 (`50.304`), verursacht also **0 % CCE-Verlangsamung** (vermeidet den `2b`-Fehlschlag), hebt aber Deutsch von `2.69` auf **`~4.4–4.8 bpt`** (**+65 % mehr deutscher Text pro Step & im Kontextfenster**).
7. **Entkoppeltes `Engram`-Input-$n$-Gram-Lookup (Layer 1–2, Jan 2026):**
   - *Vorerst geparkt* zugunsten eines reparierten `UltraMemV2-CL` + `49.152`-Tokenizers (vermeidet doppelte Lookup-Komplexität).
8. **Batch-Size-Scaling (`32k–65k` Tokens/Step auf 16 GB VRAM) + `Best-Fit Packing` + Deterministische Epochen-Permutation + WSD-Souping:**
   - Nutzt die freien `13 GB` VRAM für rauschärmere Muon-Batches, eliminiert Dokument-Zerstückelung und zieht aus dem WSD-Cooldown durch Checkpoint-Averaging gratis Qualität.

#### Kategorie 3: Radikal dichterer EN+DE Pre-Training-Daten-Mix & 3-Phasen-Curriculum

Statt `85 % FineWeb-Edu + 15 % rohes FineWeb-2 DE`:

| Phase | Anteil | Datensatz | Rolle |
| :--- | :---: | :--- | :--- |
| **Basis (0–85 %)** | `35 %` | `nvidia/ClimbMix` | Cluster-optimierter, extrem tokeneffizienter EN-Kern |
| | `15 %` | `HuggingFaceFW/finepdfs-edu` | Fachbücher, PDFs, Formeln, logische Struktur |
| | `18 %` | `epfml/FineWeb2-HQ` (`deu_Latn`) | Classifier-gefiltertes Qualitäts-Deutsch |
| | `7 %` | `PleIAs/common_corpus` (DE) | Gemeinfreie DE-Bücher/Gesetze (**EU-AI-Act-sauber für Pitch!**) |
| | `15 %` | `Stack-Edu` (Python, SQL, JSON, C++) | Strukturierte Logik + Vorbereitung für `BFCL`/`IFEval` |
| | `10 %` | `HuggingFaceTB/finemath-4plus` | Formale Mathe-Dichte für `GSM8K`/`GPQA` |
| **Cooldown (85–100 %)** | Hochfahren | **`PleIAs/SYNTH`** (native `<think>`-Traces, EN+DE) + `FineMath` + `Code` + `2–3 %` EN↔DE-Paralleldaten | Zündet natives Reasoning + EN$\leftrightarrow$DE-Skill-Transfer direkt am Ende des WSD-Schedules |

- **Data-Constrained Scaling (Muennighoff et al.):** Auf einem `1× 4060 Ti`-Budget schlagen **2 Epochen über 1,5–2B extrem dichte, offline gefilterte Tokens** (`= 3–4B` Trainings-Tokens) fast immer 1 Epoche über verrauschtes Web.

---

## Teil 3 — Minotaur Masterplan: Vereinigung von Pre-Training, Mid-Training, Continual Post-Training & Inference

Dieser Masterplan führt Teil 1 und Teil 2 zu **einem geschlossenen System** zusammen.

### 1. Die 3-Zeitskalen-Gesamtarchitektur (`Minotaur-CL`)

```mermaid
flowchart LR
    X["Input Stream (EN + DE + Code)"] --> T1["Zeitskala 1: WAKE / FAST\nDoubleGatedConv + Gated DeltaNet + Global MLA\n(Session State & Delta-Rule Erasure)"]
    T1 --> T2["Zeitskala 2: EPISODISCH / LOKAL\nUltraMemV2-CL (4 Tables, L2-Keys, Bias-Balance, TDQKR)\nWrite: SMFT (TF-IDF + Surprise-Bandpass + Sparse SGD)\nOverwrite: LOKA/WISE Conflict-Mask (Side-Table)\nEvict: utility_ema & Self-Growth"]
    T2 --> T3["Zeitskala 3: KORTEX / SLOW\nCoLA Backbone + Run-2 Huginn Looped Core\n(Im Wake eingefroren; Multi-Hop Loop R=1..8)"]
    T2 -. "Verified Sleep Cycle\n(SDFT + RLVR + 5% Real Anchor)" .-> T3
    T3 --> Y["Output + Adaptive Test-Time Compute"]
```

- **Zeitskala 1 — Wake / Fast (Sekunden bis Session):**
  `DoubleGatedShortConv` + **`Gated DeltaNet`** (falls in Gate 1 schneller/besser als SWA) + `Global MLA`. Nimmt Session-Kontext und direkte Korrekturen per Delta-Rule ($I - \beta_t k_t k_t^\top$) auf, ohne Langzeitgewichte zu berühren.
- **Zeitskala 2 — Episodisch / Lokalisiert (Minuten bis Tage):**
  **`UltraMemV2-CL`** (4 Tables + TDQKR, ~300–400M Memory-Params auf `mid_500m`, inkl. dedizierter Episodic/Side-Table-Reserve) übernimmt:
  - **Write (SMFT):** TF-IDF-Slot-Masking gegen eingefrorenen Pre-Training-Hintergrundkorpus ($\text{IDF}_{\text{bg}}$) + **Surprise-Bandpass-Filter** + **Zero-WD Localized Sparse SGD**.
  - **Overwrite (Konflikte):** `LOKA`/`WISE`-inspiriertes Conflict-Routing – alter Konflikt-Slot wird lokal gedämpft/maskiert, neuer Fakt in dedizierte/freie Episodic-Slots geschrieben.
  - **Evict & Grow:** Slot-Metadaten `(df_bg, last_used_step, utility_ema)` schützen Basiswissen und recyceln tote Episoden-Slots; bei Sättigung greift **Self-Growth**.
- **Zeitskala 3 — Langsam / Kortex & Reasoning (Wochen):**
  **`CoLA-SwiGLU Backbone` + `Run-2 Huginn Looped Core`**. Im Wake-Betrieb **komplett eingefroren**; Updates erfolgen ausschließlich in kontrollierten **Sleep-Zyklen**.

#### Der architektonische Clou gegen `MQuAKE` / `RippleEdits` (Pitch-Alleinstellungsmerkmal)
Im aktuellen [run2.py#L257](file:///home/henry/Documents/Henry/minotaur/minotaur_models/run2.py#L257) wird `UltraMemV2` bei `r >= 1` deaktiviert (`run_ultramem=False`).
- **Hypothese (Minotaur Multi-Hop Memory Looping):** Wenn `UltraMemV2` in **Loop 0 UND Loop 1+** (auf den aktiven MoR-Tokens) erneut abgefragt werden darf, kann Loop 0 den frisch editierten Fakt A abrufen (*„CEO von X = B“*), $h^{(1)}$ aktualisieren, und Loop 1 schlägt mit $h^{(1)}$ gezielt den Folge-Fakt B nach (*„B wurde geboren in Berlin“*).

---

### 2. Wie Continual Learning die 4 Phasen radikal umbaut

- **Phase 1 — Pre-Training („Plastischer Kortex + Ausbalanciertes Memory“):**
  Baut EN+DE-Kompetenz, starkes **In-Context Learning (ICL)** (Voraussetzung für `SDFT`), lebendige MLPs (`0 %` tote Layer) und `>80 %` aktives `UltraMemV2-CL`. Parallel läuft die **faire Iso-FLOP Standard-Dense-Baseline**.
- **Phase 2 — Komprimiertes Mid-Training („Architektur-Übergang statt Daten-Dump“):**
  1. Context-Extension (`1k -> 4k -> 8k`) per RoPE-ABF + DeltaNet.
  2. Verlustfreies Run-2 Huginn Loop-Upcycling (inkl. Zero-Init `tanh` und Multi-Hop-UltraMem-Option).
  3. Einfrieren von $\text{IDF}_{\text{bg}}$ über 1.000 repräsentative Pre-Training-Batches.
- **Phase 3 — Continual Post-Training („Tod dem klassischen Massen-SFT“):**
  1. **Minimaler Format-Cold-Start** (nur wenige `10k` Beispiele für `<think>`, Tool-JSON, Chat).
  2. **`SDFT` (Reverse KL)** für nicht-verifizierbare Domänen, Deutsch-Stilistik und `CaseReportBench`.
  3. **On-Policy `RLVR` (`GRPO`/`RLOO`, *RL's Razor*)** für `IFEval`, `IFBench`, `Multi-IF`, `GSM8K`, `BFCLv3/v4`, `τ²-Bench` – trainiert gleichzeitig Run-2 Test-Time-Scaling ($R=4/8 > R=1$).
  4. **Verified Sleep & Dreaming Consolidation** nur mit externer Verifikation + **5 % Real-Anchor-Replay** + Dormant-Neuron-Audit.
- **Phase 4 — Inference-Time Compute:**
  Adaptives Looping ($R \in \{1..8\}$), Multi-Hop-`UltraMemV2`-Retrieval, `Gated DeltaNet` Session-State und Verifikation.

---

### 3. Gestufte, falsifizierbare Experiment-Roadmap (`1× RTX 4060 Ti 16 GB`)

| Gate | Zeitbudget | Inhalt & Ziel | Hartes `GO / NO-GO`-Kriterium |
| :--- | :---: | :--- | :--- |
| **Gate 0: Forensik-Fix** | `1–2 h` | `Muon v2` + `CoLA-SwiGLU` (vs. `LeakyReLU²`) + `UltraMemV2-CL` (L2-Keys + Bias-Balancing) auf `proxy_150m` | **`0 %` tote Layer**, **`>75 %` aktive UltraMem-Slots** in 65k Tokens, klar besserer BPB als altes `3a`/`mid_500m`-Setup |
| **Gate 1: Architektur-Ablations** | `~8 h` | Einzeln A/B gegen Gate 0: (a) `Gated DeltaNet` vs. SWA, (b) `mHC` + `Value Residual`, (c) `49k` EN+DE-Tokenizer + neuer Daten-Mix, (d) Batch `32k–65k` + `Best-Fit` | Nur echte A/B-Gewinner kommen in den Haupt-Build |
| **Gate 2: Isolierter CL-Proof** | `4–8 h` | `SMFT` auf `UltraMemV2-CL` vs. Full-FT vs. LoRA auf Fakten-Stream + Conflict-Overwrite + **`MQuAKE`-Mini** (`R=1` vs. `R=4` Multi-Hop) | `SMFT` schlägt LoRA/Full-FT massiv bei $\text{BWT}$; `R=4` schlägt `R=1` bei Multi-Hop nach Edits |
| **Gate 3: `mid_500m` PoC + Dense Baseline** | `36–48 h` | `1.5B–2B` eindeutige Ultra-Dense EN+DE Tokens (`uint16`), 2 Epochen (`3–4B` Tokens) + **Iso-FLOP Dense-Baseline** (`proxy_150m` 2–4 h & `mid_500m`-Slice 6–8 h) | Reproduzierbarer Effizienz- & CL-Nachweis vor `target_3b` und Pitch |

---

## Teil 4 — Konkrete Grill-Checkliste fürs Second-Model-Review („Was genau angegriffen werden soll“)

Bitte greife den gesamten Entwurf oben (Teile 0–3) in diesen **5 Blöcken** schonungslos an:

1. **Forensik & Pre-Training-Fixes:**
   - Ist unsere Diagnose der 14/20 toten MLPs und 99,4 % toten UltraMem-Slots vollständig, oder übersehen wir einen zweiten Code-/Mathe-Bug (z. B. `LOMO` per-param Clipping statt Global-Norm, `Self-Growth`-Symmetrie, `CoLA`-Rank-Bottlenecks)?
   - Funktioniert **DeepSeek-V3-style Auxiliary-Loss-Free Bias-Balancing** wirklich stabil auf faktorisierten Product-Keys (`s1 + s2` Grid), oder braucht es eine andere Balance-Mechanik?
2. **Over-Engineering- & Komplexitäts-Check (4060 Ti `sm_89`):**
   - Welche Komponenten in Gate 1 (`Gated DeltaNet`, `mHC` mit 4 Streams + Sinkhorn unter `LOMO` + `torch.compile`, `Value Residual`, `Polar Express`, `NorMuon`, `TDQKR`) sind unnötige Komplexität oder Performance-Fallen auf `1× RTX 4060 Ti 16 GB` und sollten sofort gestrichen werden?
3. **Continual-Learning-Stresstest:**
   - Wo bricht `UltraMemV2-SMFT` + Episodic Side-Table + Run-2 Multi-Hop (`MQuAKE`) mathematisch oder praktisch zuerst?
   - Konkret: Wie lösen wir **Conflict-Detection ohne externes Oracle**, wie verhindern wir **Routing Drift** wenn Keys leicht mitlernen, hält das **Zero-WD Sparse SGD** auch bei langen Sequenzen, und ist die **`SDFT`-ICL-Schwelle bei `500M`** überhaupt realistisch?
4. **Daten, Tokenizer & Token-Budget:**
   - Ist `1.5B–2B` eindeutige Tokens × 2 Epochen (`3B–4B` Trainings-Tokens) mit eigenem `49.152`-BPE + `ClimbMix`/`FinePDFs`/`FineWeb2-HQ DE`/`Common Corpus`/`Stack-Edu`/`FineMath`/`SYNTH` realistisch, um eine starke Basis gegen `LFM2-700M` / `LFM2.5-350M` zu bauen – oder fehlt ein entscheidender Hebel?
5. **Pitch- & Datacenter-Realitätscheck:**
   - Überzeugt das geplante Paket (Iso-FLOP Dense-Baseline + `UltraMemV2-SMFT` + Run-2 Multi-Hop `MQuAKE`-Proof) einen kritischen ML-Reviewer oder Datacenter-Grant-Gutachter – oder welche eine Killer-Ablation fehlt noch?
