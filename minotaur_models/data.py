"""Daten-Pipeline für Modell A & B (kompatibel mit minotaur_exp/cache/, EoS-Packing & Offline-Distill)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


class GPT2TokenizerWrapper:
    def __init__(self):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained("gpt2")
        self.eos_token_id = int(self.tok.eos_token_id if self.tok.eos_token_id is not None else 50256)
        self.vocab_size = len(self.tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


def _iter_texts(preset: str, split: str = "train", max_docs: int = 500_000, logger=print) -> Iterator[str]:
    if preset == "fineweb_edu":
        try:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            skipped = 0 if split == "train" else 20_000
            for idx, row in enumerate(ds):
                if idx < skipped:
                    continue
                if idx >= skipped + max_docs:
                    break
                txt = row.get("text", "")
                if txt:
                    yield txt
            return
        except Exception as exc:
            logger(f"[Data] fineweb_edu Fallback auf lokales tinystories ({exc})")
            preset = "tinystories"

    if preset == "tinystories":
        from datasets import load_dataset

        hf_split = "validation" if split == "val" else "train"
        ds = load_dataset("roneneldan/TinyStories", split=hf_split)
        for idx, row in enumerate(ds):
            if idx >= max_docs:
                break
            txt = row.get("text", "")
            if txt:
                yield txt
        return

    rng = random.Random(42 if split == "train" else 1337)
    vocab = ["minotaur", "transformer", "memory", "kernel", "latency", "python", "matrix", "token", "layer", "scale"]
    for _ in range(min(max_docs, 20_000)):
        yield " ".join(rng.choice(vocab) for _ in range(48)) + "\n"


def prepare_or_load_corpus(
    preset: str,
    tokenizer: GPT2TokenizerWrapper,
    cache_dir: Path,
    train_tokens: int = 50_000_000,
    val_tokens: int = 2_000_000,
    logger=print,
) -> dict:
    tag = f"{preset}_gpt2_{tokenizer.vocab_size}_{train_tokens}_{val_tokens}"
    out_dir = cache_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    if meta_path.exists() and train_bin.exists() and val_bin.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        logger(f"[Data] Cache geladen '{tag}' (bytes/token={meta['bytes_per_token']:.3f})")
        return {"train_bin": train_bin, "val_bin": val_bin, **meta}

    logger(f"[Data] Baue Korpus-Cache '{tag}'...")

    def _fill(split: str, target_toks: int, dst_path: Path) -> tuple[int, int]:
        mm = np.memmap(dst_path, dtype=np.uint32, mode="w+", shape=(target_toks,))
        idx, total_bytes = 0, 0
        batch: list[str] = []
        for txt in _iter_texts(preset, split=split, logger=logger):
            batch.append(txt)
            if len(batch) < 256:
                continue
            for t_ids, t_str in zip(tokenizer.encode_batch(batch), batch):
                if not t_ids:
                    continue
                ids = t_ids + [tokenizer.eos_token_id]
                n = min(len(ids), target_toks - idx)
                if n > 0:
                    mm[idx : idx + n] = np.asarray(ids[:n], dtype=np.uint32)
                    idx += n
                    total_bytes += len(t_str.encode("utf-8"))
                if idx >= target_toks:
                    break
            batch.clear()
            if idx >= target_toks:
                break
        mm.flush()
        return idx, total_bytes

    n_tr, b_tr = _fill("train", train_tokens, train_bin)
    n_va, _ = _fill("val", val_tokens, val_bin)
    bpt = float(b_tr) / float(max(1, n_tr))
    meta = {"train_tokens": n_tr, "val_tokens": n_va, "bytes_per_token": bpt, "eos_id": tokenizer.eos_token_id}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"train_bin": train_bin, "val_bin": val_bin, **meta}


class PackedDataset:
    """Zero-Padding Sequence Packing mit EoS-basierten Document-IDs."""

    def __init__(self, bin_path: Path, seq_len: int, eos_id: int):
        self.data = np.memmap(bin_path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.n_chunks = max(1, (len(self.data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.n_chunks

    def sample_batch(self, batch_size: int, seq_len: int, rng: random.Random, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        max_start = max(1, len(self.data) - seq_len - 1)
        indices = [rng.randrange(self.n_chunks) for _ in range(batch_size)]
        xs, ys, docs = [], [], []
        for idx in indices:
            start = min(idx * self.seq_len, max_start)
            chunk = np.asarray(self.data[start : start + seq_len + 1], dtype=np.int64)
            x = torch.from_numpy(chunk[:-1].copy())
            y = torch.from_numpy(chunk[1:].copy())
            is_eos = (x == self.eos_id).to(torch.int64)
            d = torch.cumsum(is_eos, dim=0) - is_eos
            xs.append(x)
            ys.append(y)
            docs.append(d)
        return (
            torch.stack(xs).to(device, non_blocking=True),
            torch.stack(ys).to(device, non_blocking=True),
            torch.stack(docs).to(device, non_blocking=True),
            indices,
        )


class OfflineTopKDistillCache:
    """Offline Top-K Logit-Cache für Modell A (kein Teacher im VRAM während des Trainings)."""

    def __init__(self, teacher_name: str, dataset: PackedDataset, cache_dir: Path, top_k: int = 16, max_chunks: int = 1024, device: str = "cuda", logger=print):
        self.top_k = top_k
        self.max_chunks = min(max_chunks, len(dataset))
        safe = teacher_name.replace("/", "_")
        out = cache_dir / f"distill_{safe}_k{top_k}_s{dataset.seq_len}_n{self.max_chunks}"
        out.mkdir(parents=True, exist_ok=True)
        self.ids_path = out / "top_ids.dat"
        self.lps_path = out / "top_lps.dat"

        shape = (self.max_chunks, dataset.seq_len, top_k)
        if not (self.ids_path.exists() and self.lps_path.exists()):
            logger(f"[Distill] Erstelle Offline Top-{top_k} Cache von '{teacher_name}' ({self.max_chunks} Chunks)...")
            from transformers import AutoModelForCausalLM

            t_model = AutoModelForCausalLM.from_pretrained(teacher_name, torch_dtype=torch.bfloat16).to(device).eval()
            mm_ids = np.memmap(self.ids_path, dtype=np.int32, mode="w+", shape=shape)
            mm_lps = np.memmap(self.lps_path, dtype=np.float16, mode="w+", shape=shape)
            with torch.no_grad():
                for i in range(self.max_chunks):
                    start = i * dataset.seq_len
                    x = torch.from_numpy(np.asarray(dataset.data[start : start + dataset.seq_len], dtype=np.int64)).unsqueeze(0).to(device)
                    logits = t_model(x).logits[0].float()
                    tv, ti = torch.topk(logits, k=top_k, dim=-1)
                    mm_ids[i] = ti.cpu().numpy().astype(np.int32)
                    mm_lps[i] = tv.cpu().numpy().astype(np.float16)
            mm_ids.flush()
            mm_lps.flush()
            del t_model
            torch.cuda.empty_cache()

        self.mm_ids = np.memmap(self.ids_path, dtype=np.int32, mode="r", shape=shape)
        self.mm_lps = np.memmap(self.lps_path, dtype=np.float16, mode="r", shape=shape)

    def get_batch(self, indices: list[int], seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        mapped = [i % self.max_chunks for i in indices]
        ids = torch.from_numpy(np.asarray(self.mm_ids[mapped, :seq_len, :], dtype=np.int64)).to(device, non_blocking=True)
        lps = torch.from_numpy(np.asarray(self.mm_lps[mapped, :seq_len, :], dtype=np.float16)).to(device, non_blocking=True)
        return ids, lps
