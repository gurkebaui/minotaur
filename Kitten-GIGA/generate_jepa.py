import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if not sys.path or sys.path[0] != _ROOT:
    sys.path.insert(0, _ROOT)

import argparse
from dataclasses import replace

import torch
from transformers import AutoTokenizer

from config import LeJEPAConfig, ModelConfig
from jepa import Transformer as JEPATransformer
from Transformer.generate import sample_next_token
from Transformer.model import Transformer as StockTransformer


class Generator:
    """Generiert Text wahlweise mit dem LeJEPA-Transformer oder dem Stock-Transformer."""

    def __init__(
        self,
        cfg,
        model_type: str = "jepa",
        checkpoint_path: str | None = None,
        max_new_tokens: int | None = None,
    ):
        self.cfg = cfg
        self.model_type = model_type
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
        self.max_seq_len = cfg.max_seq_len
        self.max_new_tokens = cfg.max_new_tokens if max_new_tokens is None else max_new_tokens

        ckpt = cfg.checkpoint_path if checkpoint_path is None else checkpoint_path
        state_dict = torch.load(ckpt, map_location=self.device)

        block_indices = [
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("blocks.") and k.split(".")[1].isdigit()
        ]
        if block_indices:
            inferred_layers = max(block_indices) + 1
            if inferred_layers != cfg.n_layers:
                print(
                    f"[{model_type.upper()}] Info: n_layers aus Checkpoint übernommen "
                    f"({inferred_layers} statt {cfg.n_layers} in config.py)"
                )
                cfg = replace(cfg, n_layers=inferred_layers)
                self.cfg = cfg

        if model_type == "jepa":
            self.model = JEPATransformer(cfg)
        elif model_type == "stock":
            self.model = StockTransformer(cfg)
        else:
            raise ValueError(f"Unbekannter model_type: {model_type!r} (erwartet 'jepa' oder 'stock').")

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int | None = None, seed: int | None = None) -> str:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        max_new_tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.max_seq_len :]
                out = self.model(context)
                logits = out[0] if isinstance(out, tuple) else out
                next_token_logits = logits[:, -1, :]

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=self.cfg.temperature,
                    top_k=self.cfg.top_k,
                    top_p=self.cfg.top_p,
                )
                input_ids = torch.cat((input_ids, next_token), dim=1)

        text = self.tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
        print(f"\n[{self.model_type.upper()}] Prompt: {prompt}")
        print(text)
        print("-" * 40)
        return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Text-Generierung für LeJEPA und Stock-Transformer")
    parser.add_argument("--jepa-ckpt", type=str, default=None, help="Pfad zum LeJEPA-Checkpoint (.pth)")
    parser.add_argument("--stock-ckpt", type=str, default=None, help="Pfad zum Stock-Transformer-Checkpoint (.pth)")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Start-Prompt")
    parser.add_argument("--max-new-tokens", type=int, default=50, help="Anzahl neuer Tokens")
    parser.add_argument("--seed", type=int, default=42, help="Seed für reproduzierbares Sampling")
    args = parser.parse_args()

    if not args.jepa_ckpt and not args.stock_ckpt:
        parser.error("Bitte mindestens --jepa-ckpt oder --stock-ckpt angeben.")

    if args.jepa_ckpt:
        jepa_gen = Generator(LeJEPAConfig(), model_type="jepa", checkpoint_path=args.jepa_ckpt)
        jepa_gen.generate(args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed)

    if args.stock_ckpt:
        stock_gen = Generator(ModelConfig(), model_type="stock", checkpoint_path=args.stock_ckpt)
        stock_gen.generate(args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed)
