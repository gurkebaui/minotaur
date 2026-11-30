"""Interaktives Streaming-Completion- & Test-Skript für Modell A, Modell B und Run 2 (inkl. 3B auf 4060 Ti)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from minotaur_models.configs import HardwareProfile, ModelAConfig, ModelBConfig, Run2Config
from minotaur_models.data import HFTokenizerWrapper
from minotaur_models.model_a import MinotaurModelA
from minotaur_models.model_b import MinotaurModelB
from minotaur_models.run2 import MinotaurRun2


def _build_model_from_checkpoint(ckpt_path: str, device: torch.device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("config", {})
    variant = cfg_dict.get("model_variant", "model_b")

    if variant == "model_a":
        cfg = ModelAConfig()
        cls = MinotaurModelA
    elif variant == "run2":
        cfg = Run2Config()
        cls = MinotaurRun2
    else:
        cfg = ModelBConfig()
        cls = MinotaurModelB

    if "scale" in cfg_dict:
        cfg.apply_scale(cfg_dict["scale"])
    for k, v in cfg_dict.items():
        if k == "hardware" and isinstance(v, dict):
            hw = HardwareProfile()
            for hk, hv in v.items():
                if hasattr(hw, hk):
                    setattr(hw, hk, hv)
            hw.use_selective_ckpt = False
            cfg.hardware = hw
        elif hasattr(cfg, k):
            setattr(cfg, k, v)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            model = cls(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, cfg, payload


def _sample_next_token(
    logits: torch.Tensor,
    generated: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    rep_penalty: float,
) -> int:
    logits = logits.float().clone()
    if rep_penalty > 1.0 and generated:
        seen = set(generated[-128:])
        for tid in seen:
            if logits[tid] > 0:
                logits[tid] /= rep_penalty
            else:
                logits[tid] *= rep_penalty

    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())

    logits = logits / temperature
    if top_k > 0 and top_k < logits.numel():
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = float("-inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits[remove] = float("-inf")
        logits = torch.empty_like(logits).scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def stream_generate(
    model,
    tok: HFTokenizerWrapper,
    prompt: str,
    device: torch.device,
    max_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    rep_penalty: float = 1.1,
    num_loops: int | None = None,
    prefix: str = "",
) -> str:
    ids = tok.encode(prompt)
    if not ids:
        ids = [tok.eos_token_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen_ids: list[int] = []
    prev_txt = ""
    t0 = time.perf_counter()

    if prefix:
        print(prefix, end="", flush=True)
    print(prompt, end="", flush=True)

    for _ in range(max_tokens):
        idx_cond = idx[:, -model.cfg.max_seq_len :]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model(idx_cond, num_loops=num_loops) if isinstance(model, MinotaurRun2) else model(idx_cond)
            h_last = h[:, -1, :]
            logits = F.linear(h_last, model.lm_head.weight.to(h_last.dtype))[0]
        next_id = _sample_next_token(logits, ids + gen_ids, temperature, top_k, top_p, rep_penalty)
        if next_id == tok.eos_token_id:
            break
        gen_ids.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
        cur_txt = tok.decode(gen_ids)
        if len(cur_txt) > len(prev_txt):
            print(cur_txt[len(prev_txt) :], end="", flush=True)
            prev_txt = cur_txt

    dt = max(1e-6, time.perf_counter() - t0)
    print(f"\n[{len(gen_ids)} Tokens in {dt:.2f}s -> {len(gen_ids)/dt:.1f} Tok/s]", flush=True)
    return prev_txt


def main() -> int:
    p = argparse.ArgumentParser(description="Minotaur Interaktives Streaming-Completion-Skript")
    p.add_argument("--checkpoint", type=str, required=True, help="Pfad zu checkpoint_final.pt / checkpoint_latest.pt")
    p.add_argument("--prompt", type=str, default=None, help="Optional: Einmaliger Prompt (nicht-interaktiv)")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--rep-penalty", type=float, default=1.1)
    p.add_argument("--loops", type=int, default=None, help="Nur Run 2: Loop-Tiefe R (z. B. 1, 2, 4)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    print(f"[Load] Lade Checkpoint '{args.checkpoint}' auf {device}...", flush=True)
    model, cfg, payload = _build_model_from_checkpoint(args.checkpoint, device)
    tok = HFTokenizerWrapper(getattr(cfg, "tokenizer_name", "gpt2"))
    p_sum = model.parameter_summary()
    vram_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    print(
        f"[Ready] variant={cfg.model_variant} total={p_sum['total']/1e6:.2f}M "
        f"step={payload.get('step', '?')} val_bpb={payload.get('val_bpb', '?')} vram={vram_mb:.1f} MB",
        flush=True,
    )

    if args.prompt is not None:
        stream_generate(
            model,
            tok,
            args.prompt,
            device,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            num_loops=args.loops,
        )
        return 0

    cur_loops = args.loops
    compare_mode = False
    temp, top_k, top_p, max_toks, rep = args.temperature, args.top_k, args.top_p, args.max_tokens, args.rep_penalty
    print("Befehle: /help, /temp <x>, /topk <k>, /topp <p>, /tokens <n>, /rep <r>, /loops <R>, /compare, /quit\n")

    while True:
        try:
            prompt = input("Prompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd = prompt.strip()
        if not cmd:
            continue
        if cmd in ("/quit", "/exit", "exit", "quit"):
            break
        if cmd == "/help":
            print("/temp <x> | /topk <k> | /topp <p> | /tokens <n> | /rep <r> | /loops <R> | /compare | /quit")
            continue
        if cmd.startswith("/temp "):
            temp = float(cmd.split()[1])
            print(f"temperature={temp}")
            continue
        if cmd.startswith("/topk "):
            top_k = int(cmd.split()[1])
            print(f"top_k={top_k}")
            continue
        if cmd.startswith("/topp "):
            top_p = float(cmd.split()[1])
            print(f"top_p={top_p}")
            continue
        if cmd.startswith("/tokens "):
            max_toks = int(cmd.split()[1])
            print(f"max_tokens={max_toks}")
            continue
        if cmd.startswith("/rep "):
            rep = float(cmd.split()[1])
            print(f"rep_penalty={rep}")
            continue
        if cmd.startswith("/loops "):
            cur_loops = int(cmd.split()[1])
            print(f"num_loops={cur_loops}")
            continue
        if cmd == "/compare":
            compare_mode = not compare_mode
            print(f"compare_mode (R=1 vs R=4) = {compare_mode}")
            continue

        if compare_mode and isinstance(model, MinotaurRun2):
            stream_generate(model, tok, prompt, device, max_toks, temp, top_k, top_p, rep, num_loops=1, prefix="[R=1] ")
            stream_generate(model, tok, prompt, device, max_toks, temp, top_k, top_p, rep, num_loops=4, prefix="[R=4] ")
        else:
            stream_generate(model, tok, prompt, device, max_toks, temp, top_k, top_p, rep, num_loops=cur_loops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
