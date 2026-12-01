# `minotaur_models` — Produktions-Code für Modell A & Modell B

Siehe [ARCHITECTURE.md](file:///home/henry/Documents/Henry/minotaur/ARCHITECTURE.md) für alle Architektur-Details, Parameter-/VRAM-Tabellen und die Run-2-Spezifikation.

## Erste kleine Test-Läufe (RTX 4060 Ti 16 GB)

Beide Läufe nutzen automatisch den bereits gecachten 50M-Token `fineweb_edu`-Korpus in `minotaur_exp/cache/` (`~3.6–4.3 GB` VRAM bei `test_small` = `336.19M` Gesamtparameter).

### Modell B (100 % From Scratch, inkl. Stage-1 -> Self-Growth)
```bash
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale test_small --hardware rtx4060ti --dataset fineweb_edu \
  --max-minutes 30 --tag first_test
```

### Modell A (External Allowed, z. B. From-Scratch Test oder Warm-Start + Distill)
```bash
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model a --scale test_small --hardware rtx4060ti --dataset fineweb_edu \
  --max-minutes 30 --tag first_test
```

Optional mit Warm-Start & Offline Top-16 Distillation:
```bash
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model a --scale test_small --warm-start pfad/zu/checkpoint.pt \
  --distill-teacher gpt2 --max-minutes 30 --tag distill_test
```

### Skalierung auf 3B (4060 Ti oder H100)
```bash
# RTX 4060 Ti 16 GB
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale target_3b --hardware rtx4060ti --max-minutes 5760

# H100 80 GB
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale target_3b --hardware h100 --max-minutes 1440
```

### Run 2 (Looped Reasoning: Loop-Upcycling aus Run 1 oder From Scratch)
```bash
# Verlustfreies Loop-Upcycling aus einem fertigen Modell-B- oder Modell-A-Checkpoint
# (sanfte 0.25x Backbone-LR + 5.0x Loop-Adapter-LR):
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model run2 --scale target_3b --upcycle-from minotaur_models/runs/<run_dir>/checkpoint_final.pt \
  --dataset fineweb_edu --train-tokens 500000000 --max-minutes 720 --tag run2_upcycle
```

### Großes Datenvolumen vorab laden (z. B. 500M oder 1B Tokens für 4–7 Tage)
```bash
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale target_3b --dataset fineweb_edu --train-tokens 500000000 --prepare-data-only
```

### Interaktives Testen / Streaming-Chat
```bash
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/chat.py \
  --checkpoint minotaur_models/runs/<run_dir>/checkpoint_final.pt
```

### EN+DE Pre-Training (`mid_500m`), Pause/Resume & Mid-Training Context Extension
```bash
# 1. Deutschen Anteil vorab laden (vorhandener 500M fineweb_edu Cache wird 1:1 wiederverwendet):
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale mid_500m --dataset fineweb_de --train-tokens 100000000 --prepare-data-only

# 2. 1-2 Tage Pre-Training (85% EN + 15% DE, jeder Zeit per Ctrl+C sauber pausierbar):
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale mid_500m \
  --dataset-mix fineweb_edu:0.85:500000000,fineweb_de:0.15:100000000 \
  --max-minutes 2160 --save-every 500 --tag mid500_b_ende

# 3. Nach Pause sauber fortsetzen (mit gleichem Gesamt-Budget --max-minutes):
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale mid_500m \
  --dataset-mix fineweb_edu:0.85:500000000,fineweb_de:0.15:100000000 \
  --max-minutes 2160 --resume minotaur_models/runs/<run_dir>/checkpoint_latest.pt

# 4. Mid-Training (Context Extension 1k -> 8k + Math/DE + 0.3x LR):
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model b --scale mid_500m --init-from minotaur_models/runs/<run_dir>/checkpoint_pre_cooldown.pt \
  --seq-len 8192 --rope-base 500000 --batch-size 1 --grad-accum 4 --lr-mult 0.3 \
  --dataset-mix fineweb_edu:0.40:500000000,finemath:0.35:100000000,cosmopedia_v2:0.15:100000000,fineweb_de:0.10:100000000 \
  --max-minutes 480 --tag mid500_ctx8k
```
