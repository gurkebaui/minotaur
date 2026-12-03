"""Trainiert den kompakten 32.768-Vocab EN+DE+Code+Math Byte-Level-BPE-Tokenizer (uint16-ready)
inkl. Single-Digit-Splitting und Fertility-Audit gegen GPT-2."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from datasets import load_dataset
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|bos|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end_turn|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
]

# Llama-3/Qwen-inspiriertes Regex mit striktem Single-Digit-Splitting (\p{N} einzeln)
PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?\p{L}+|"
    r"\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)

SOURCES = [
    # (name, repo, cfg, weight_bytes_frac, skip_docs)
    ("climbmix", "karpathy/climbmix-400b-shuffle", None, 0.40, 25_000),
    ("fineweb2_hq_de", "epfml/FineWeb2-HQ", "deu_Latn", 0.25, 20_000),
    ("wiki_de", "wikimedia/wikipedia", "20231101.de", 0.10, 10_000),
    ("opc_code", "OpenCoder-LLM/opc-fineweb-code-corpus", None, 0.15, 15_000),
    ("finemath", "HuggingFaceTB/finemath", "finemath-4plus", 0.10, 10_000),
]


def collect_texts(target_mb: float = 220.0) -> tuple[list[str], dict[str, list[str]]]:
    target_bytes = int(target_mb * 1024 * 1024)
    train_texts: list[str] = []
    audit_slices: dict[str, list[str]] = {}

    for name, repo, cfg, frac, skip_docs in SOURCES:
        budget = int(target_bytes * frac)
        ds = load_dataset(repo, name=cfg, split="train", streaming=True)
        got = 0
        n_docs = 0
        audit_docs: list[str] = []
        t0 = time.perf_counter()
        for idx, row in enumerate(ds):
            txt = row.get("text") or row.get("content") or ""
            if not txt:
                continue
            if idx < 200:
                if len(audit_docs) < 100:
                    audit_docs.append(txt[:4000])
                continue
            if idx < skip_docs:
                continue
            b = len(txt.encode("utf-8", errors="ignore"))
            if b < 32:
                continue
            train_texts.append(txt)
            got += b
            n_docs += 1
            if got >= budget:
                break
        audit_slices[name] = audit_docs
        print(
            f"[TokData] {name:16s}: {got / (1024*1024):6.1f} MB ({n_docs:,} docs, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return train_texts, audit_slices


def main() -> int:
    out_dir = Path("/home/henry/Documents/Henry/minotaur/minotaur_models/tokenizer_minotaur_32k")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    texts, audit_slices = collect_texts(target_mb=220.0)
    print(f"[TrainTok] Starte BPE-Training auf {len(texts):,} Dokumenten (vocab=32,768)...", flush=True)

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PAT_STR), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=32_768,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        unk_token=None,
        additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in ("<|bos|>", "<|endoftext|>", "<|pad|>")],
        model_max_length=32768,
    )
    fast_tok.save_pretrained(str(out_dir))
    print(f"[TrainTok] Gespeichert in {out_dir} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Mandatory Verification & Fertility Audit
    reloaded = AutoTokenizer.from_pretrained(str(out_dir))
    assert len(reloaded) == 32_768, f"Expected vocab 32768, got {len(reloaded)}"
    digits = reloaded.encode("123456", add_special_tokens=False)
    assert len(digits) == 6, f"Single-digit splitting failed: {digits}"

    for probe in (
        "Größere Bäume überqueren Straßen in München — äöüÄÖÜß!",
        "    def foo(x: int = 1) -> int:\n        return x + 42\n",
        '{"tool": "calc", "args": {"a": 123, "b": 45.67}}',
    ):
        dec = reloaded.decode(reloaded.encode(probe, add_special_tokens=False))
        assert dec == probe, f"Roundtrip mismatch: {dec!r} != {probe!r}"

    gpt2 = AutoTokenizer.from_pretrained("gpt2")
    audit_slices["json_probe"] = [
        '{"name": "get_weather", "arguments": {"city": "München", "days": 3, "units": "metric"}}' for _ in range(50)
    ]

    audit = {"vocab_size": len(reloaded), "single_digit_ok": True, "roundtrip_ok": True, "domains": {}}
    for dom, docs in audit_slices.items():
        b_tot = sum(len(d.encode("utf-8")) for d in docs)
        t_new = sum(len(x) for x in reloaded(docs, add_special_tokens=False)["input_ids"])
        t_gpt2 = sum(len(x) for x in gpt2(docs, add_special_tokens=False)["input_ids"])
        bpt_new = b_tot / max(1, t_new)
        bpt_gpt2 = b_tot / max(1, t_gpt2)
        audit["domains"][dom] = {
            "bytes": b_tot,
            "minotaur_32k_bpt": round(bpt_new, 3),
            "gpt2_bpt": round(bpt_gpt2, 3),
            "compression_gain_pct": round(100.0 * (bpt_new / bpt_gpt2 - 1.0), 2),
        }
        print(
            f"[Fertility] {dom:16s}: minotaur_32k={bpt_new:.3f} bpt vs gpt2={bpt_gpt2:.3f} bpt ({audit['domains'][dom]['compression_gain_pct']:+.1f}%)",
            flush=True,
        )

    (out_dir / "fertility_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
