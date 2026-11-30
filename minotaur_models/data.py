

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


class HFTokenizerWrapper:
    """Generischer HuggingFace-Tokenizer-Wrapper (Standard: 'gpt2', für Modell A z. B. 'Qwen/Qwen3.5-9B')."""

    def __init__(self, model_name: str = "gpt2"):
        from transformers import AutoTokenizer

        self.name = model_name
        self.safe_name = "gpt2" if model_name == "gpt2" else model_name.replace("/", "_")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.eos_token_id = int(self.tok.eos_token_id if self.tok.eos_token_id is not None else 50256)
        self.vocab_size = max(len(self.tok), int(getattr(self.tok, "vocab_size", 0)))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


class GPT2TokenizerWrapper(HFTokenizerWrapper):
    def __init__(self):
        super().__init__("gpt2")


def _iter_texts(preset: str, split: str = "train", max_docs: int | None = None, logger=print) -> Iterator[str]:
    if preset == "fineweb_edu":
        try:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            # Val strikt am Anfang (0..20k), Train erst dahinter (>=25k) -> kein Train/Val Data Leakage
            skipped = 0 if split == "val" else 25_000
            doc_limit = (20_000 if max_docs is None else min(max_docs, 20_000)) if split == "val" else max_docs
            for idx, row in enumerate(ds):
                if idx < skipped:
                    continue
                if doc_limit is not None and idx >= skipped + doc_limit:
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
            if max_docs is not None and idx >= max_docs:
                break
            txt = row.get("text", "")
            if txt:
                yield txt
        return

    rng = random.Random(42 if split == "train" else 1337)
    vocab = ["minotaur", "transformer", "memory", "kernel", "latency", "python", "matrix", "token", "layer", "scale"]
    n_syn = min(max_docs, 100_000) if max_docs is not None else 100_000
    for _ in range(n_syn):
        yield " ".join(rng.choice(vocab) for _ in range(48)) + "\n"


def prepare_or_load_corpus(
    preset: str,
    tokenizer: HFTokenizerWrapper,
    cache_dir: Path,
    train_tokens: int = 50_000_000,
    val_tokens: int = 2_000_000,
    logger=print,
) -> dict:
    tag = f"{preset}_{tokenizer.safe_name}_{tokenizer.vocab_size}_{train_tokens}_{val_tokens}"
    out_dir = cache_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    if meta_path.exists() and train_bin.exists() and val_bin.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        logger(f"[Data] Cache geladen '{tag}' (bytes/token={meta['bytes_per_token']:.3f})")
        return {"train_bin": train_bin, "val_bin": val_bin, **meta}

    logger(f"[Data] Baue Korpus-Cache '{tag}' (train={train_tokens/1e6:.1f}M, val={val_tokens/1e6:.1f}M Tokens)...")

    def _fill(split: str, target_toks: int, dst_path: Path) -> tuple[int, int]:
        import time

        mm = np.memmap(dst_path, dtype=np.uint32, mode="w+", shape=(target_toks,))
        idx, total_bytes = 0, 0
        next_log = max(1, min(target_toks // 10, 25_000_000))
        t0 = time.perf_counter()
        batch: list[str] = []
        for txt in _iter_texts(preset, split=split, max_docs=None, logger=logger):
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
                if idx >= next_log and idx < target_toks:
                    dt = max(1e-3, time.perf_counter() - t0)
                    rate = idx / dt
                    eta = (target_toks - idx) / max(1.0, rate)
                    logger(f"[Data:{split}] {idx/1e6:.1f}M / {target_toks/1e6:.1f}M Tokens ({100.0*idx/target_toks:.0f}%, ETA {eta/60:.1f} min)")
                    next_log += max(1, min(target_toks // 10, 25_000_000))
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

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: random.Random,
        device: torch.device,
        max_chunk_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        max_start = max(1, len(self.data) - seq_len - 1)
        if max_chunk_idx is not None:
            limit = max(1, min(self.n_chunks, int(max_chunk_idx)))
            stride = self.seq_len
        else:
            limit = max(1, (len(self.data) - 1) // seq_len)
            stride = seq_len

        indices = [rng.randrange(limit) for _ in range(batch_size)]
        xs, ys, docs = [], [], []
        for idx in indices:
            start = min(idx * stride, max_start)
            chunk = np.asarray(self.data[start : start + seq_len + 1], dtype=np.int64)
            x = torch.from_numpy(chunk[:-1].copy())
            y = torch.from_numpy(chunk[1:].copy())
            is_eos = (x == self.eos_id).to(torch.int64)
            d = torch.cumsum(is_eos, dim=0) - is_eos
            xs.append(x)
            ys.append(y)
            docs.append(d)
        bx, by, bd = torch.stack(xs), torch.stack(ys), torch.stack(docs)
        if device.type == "cuda":
            return (
                bx.pin_memory().to(device, non_blocking=True),
                by.pin_memory().to(device, non_blocking=True),
                bd.pin_memory().to(device, non_blocking=True),
                indices,
            )
        return bx.to(device), by.to(device), bd.to(device), indices


class OfflineTopKDistillCache:

    def __init__(
        self,
        teacher_name: str,
        dataset: PackedDataset,
        cache_dir: Path,
        top_k: int = 16,
        max_chunks: int = 1024,
        device: str = "cuda",
        logger=print,
        student_tokenizer: HFTokenizerWrapper | None = None,
        batch_size: int = 4,
        load_in_4bit: bool = True,
    ):
        self.top_k = top_k
        self.max_chunks = min(max_chunks, len(dataset))
        safe = teacher_name.replace("/", "_")
        out = cache_dir / f"distill_{safe}_k{top_k}_s{dataset.seq_len}_n{self.max_chunks}"
        out.mkdir(parents=True, exist_ok=True)
        self.ids_path = out / "top_ids.dat"
        self.lps_path = out / "top_lps.dat"

        if student_tokenizer is not None:
            from transformers import AutoTokenizer

            t_tok = AutoTokenizer.from_pretrained(teacher_name)
            t_vocab = max(len(t_tok), int(getattr(t_tok, "vocab_size", 0)))
            probe = "The quick brown fox"
            s_ids = student_tokenizer.encode(probe)
            t_ids = t_tok.encode(probe, add_special_tokens=False)
            if t_vocab != student_tokenizer.vocab_size or t_ids != s_ids:
                raise ValueError(
                    f"Teacher-Tokenizer '{teacher_name}' (vocab={t_vocab}, probe={t_ids}) ist inkompatibel mit "
                    f"Student-Tokenizer '{student_tokenizer.name}' (vocab={student_tokenizer.vocab_size}, probe={s_ids})!"
                )

        shape = (self.max_chunks, dataset.seq_len, top_k)
        if not (self.ids_path.exists() and self.lps_path.exists()):
            logger(f"[Distill] Erstelle Offline Top-{top_k} Cache von '{teacher_name}' ({self.max_chunks} Chunks, bs={batch_size}, 4bit={load_in_4bit})...")
            from transformers import AutoModelForCausalLM

            if load_in_4bit and str(device).startswith("cuda"):
                try:
                    import accelerate  # noqa: F401
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig
                except Exception as exc:
                    raise RuntimeError(
                        f"4-Bit-Laden für Teacher '{teacher_name}' auf RTX 4060 Ti erfordert 'bitsandbytes' und 'accelerate': "
                        "pip install bitsandbytes accelerate (oder --distill-no-4bit auf H100/kleinen Modellen)."
                    ) from exc
                q_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                t_model = AutoModelForCausalLM.from_pretrained(teacher_name, quantization_config=q_cfg, device_map="auto").eval()
            else:
                t_model = AutoModelForCausalLM.from_pretrained(teacher_name, torch_dtype=torch.bfloat16).to(device).eval()

            mm_ids = np.memmap(self.ids_path, dtype=np.int32, mode="w+", shape=shape)
            mm_lps = np.memmap(self.lps_path, dtype=np.float16, mode="w+", shape=shape)
            bs = max(1, int(batch_size))
            with torch.no_grad():
                for i0 in range(0, self.max_chunks, bs):
                    i1 = min(i0 + bs, self.max_chunks)
                    batch_x = [
                        np.asarray(dataset.data[idx * dataset.seq_len : (idx + 1) * dataset.seq_len], dtype=np.int64)
                        for idx in range(i0, i1)
                    ]
                    x = torch.from_numpy(np.stack(batch_x, axis=0)).to(device)
                    logits = t_model(x).logits.float()
                    tv, ti = torch.topk(logits, k=top_k, dim=-1)
                    mm_ids[i0:i1] = ti.cpu().numpy().astype(np.int32)
                    mm_lps[i0:i1] = tv.cpu().numpy().astype(np.float16)
                    if i0 == 0 or (i1 % 64 == 0) or i1 == self.max_chunks:
                        logger(f"[Distill] Pre-Processing {i1}/{self.max_chunks} Chunks...")
            mm_ids.flush()
            mm_lps.flush()
            del t_model
            torch.cuda.empty_cache()

        self.mm_ids = np.memmap(self.ids_path, dtype=np.int32, mode="r", shape=shape)
        self.mm_lps = np.memmap(self.lps_path, dtype=np.float16, mode="r", shape=shape)

    def get_batch(self, indices: list[int], seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if any(i < 0 or i >= self.max_chunks for i in indices):
            raise ValueError(
                f"OfflineTopKDistillCache Index out of bounds (erhalten {indices}, erlaubt [0, {self.max_chunks})). "
                "Bitte max_chunk_idx beim Sampling begrenzen oder --distill-max-chunks erhöhen."
            )
        ids = torch.from_numpy(np.asarray(self.mm_ids[indices, :seq_len, :], dtype=np.int64))
        lps = torch.from_numpy(np.asarray(self.mm_lps[indices, :seq_len, :], dtype=np.float16))
        if device.type == "cuda":
            return ids.pin_memory().to(device, non_blocking=True), lps.pin_memory().to(device, non_blocking=True)
        return ids.to(device), lps.to(device)

    def get_batch_optional(
        self, indices: list[int], seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Liefert Top-K Logits wenn alle Batch-Chunks im Cache sind, sonst (None, None) für reines CE."""
        if any(i < 0 or i >= self.max_chunks for i in indices):
            return None, None
        return self.get_batch(indices, seq_len, device)
