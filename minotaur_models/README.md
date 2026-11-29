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
# Verlustfreies Loop-Upcycling aus einem fertigen Modell-B- oder Modell-A-Checkpoint:
/home/henry/miniconda3/envs/minotaur/bin/python minotaur_models/train.py \
  --model run2 --scale test_small --upcycle-from minotaur_models/runs/<run_dir>/checkpoint_final.pt \
  --dataset fineweb_edu --max-minutes 30 --tag run2_upcycle_test
```
