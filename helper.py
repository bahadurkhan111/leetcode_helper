"""
Sorting Code Helper – inference interface.

Usage
-----
Interactive mode (REPL):
    python helper.py

One-shot mode:
    python helper.py --problem "Implement merge sort"
    python helper.py --problem "Sort colors in-place" --prompt "def sortColors(nums):"
    python helper.py --problem "Implement quicksort" --max_tokens 200 --temperature 0.7

Show dataset examples (no model needed):
    python helper.py --show_examples
    python helper.py --show_examples --algorithm merge_sort
"""

import argparse
import os
import sys
import textwrap

import torch

from data.sorting_dataset import SORTING_EXAMPLES, get_all_examples
from tokenizer import CharTokenizer
from model.transformer import SortingCodeTransformer, TransformerConfig


# ---------------------------------------------------------------------------
# Helper class
# ---------------------------------------------------------------------------

class SortingHelper:
    """
    Wraps a trained SortingCodeTransformer and exposes a simple
    `complete(problem, prompt)` interface.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints", device: str = "auto"):
        self.checkpoint_dir = checkpoint_dir

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else
                "mps" if torch.backends.mps.is_available() else
                "cpu"
            )
        else:
            self.device = torch.device(device)

        self.tokenizer = None
        self.model = None

    def load(self, checkpoint: str = "best.pt") -> bool:
        """
        Load the tokenizer and model from a checkpoint directory.
        Returns True on success, False if the checkpoint is not found.
        """
        tok_path = os.path.join(self.checkpoint_dir, "tokenizer.json")
        ckpt_path = os.path.join(self.checkpoint_dir, checkpoint)

        if not os.path.exists(tok_path) or not os.path.exists(ckpt_path):
            return False

        self.tokenizer = CharTokenizer.load(tok_path)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg: TransformerConfig = ckpt["cfg"]
        self.model = SortingCodeTransformer(cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        return True

    def complete(
        self,
        problem: str,
        prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
    ) -> str:
        """
        Generate a Python code completion for a sorting problem.

        Args:
            problem:     Natural language description of the problem.
            prompt:      Optional partial code to continue from.
            max_tokens:  Maximum new tokens to generate.
            temperature: Sampling temperature.
            top_k:       Top-k sampling parameter.

        Returns:
            Generated Python code string (without the prompt prefix).
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        # Build the input text
        text = self.tokenizer.format_example(problem)
        if prompt:
            text += prompt

        input_ids = torch.tensor(
            [self.tokenizer.encode(text)], dtype=torch.long, device=self.device
        )

        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            end_id=self.tokenizer.end_id,
        )

        # Decode only the newly generated tokens
        new_ids = output_ids[0, input_ids.size(1):].tolist()
        generated = self.tokenizer.decode(new_ids, skip_special=False)

        # Strip everything after <|end|>
        end_tok = "<|end|>"
        if end_tok in generated:
            generated = generated[: generated.index(end_tok)]

        return (prompt + generated).rstrip()


# ---------------------------------------------------------------------------
# Dataset browser
# ---------------------------------------------------------------------------

def show_examples(algorithm: str = None):
    """Print dataset examples to stdout."""
    examples = [
        ex for ex in get_all_examples()
        if algorithm is None or ex["algorithm"] == algorithm
    ]
    if not examples:
        print(f"No examples found for algorithm='{algorithm}'")
        return

    for ex in examples:
        print("=" * 70)
        print(f"  ID         : {ex['id']}")
        print(f"  Algorithm  : {ex['algorithm']}")
        print(f"  Difficulty : {ex['difficulty']}")
        print(f"  Problem    : {textwrap.fill(ex['problem'], width=66, subsequent_indent='               ')}")
        print()
        print("  Solution:")
        for line in ex["solution"].splitlines():
            print(f"    {line}")
    print("=" * 70)
    print(f"\n{len(examples)} example(s) shown.")


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════╗
║        Sorting Code Helper  –  Python Edition        ║
╚══════════════════════════════════════════════════════╝
Type a sorting problem description and press Enter twice.
Commands:  :quit  :examples  :examples <algorithm>
"""

PROMPT = "\n[problem]> "


def repl(helper: SortingHelper, max_tokens: int, temperature: float):
    print(BANNER)
    try:
        while True:
            try:
                lines = []
                print(PROMPT, end="", flush=True)
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)

                user_input = "\n".join(lines).strip()
                if not user_input:
                    continue

                if user_input.lower() in (":quit", ":exit", ":q"):
                    print("Bye!")
                    break

                if user_input.lower().startswith(":examples"):
                    parts = user_input.split(maxsplit=1)
                    algo = parts[1] if len(parts) > 1 else None
                    show_examples(algo)
                    continue

                print("\n[generating...]\n")
                result = helper.complete(
                    problem=user_input,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                print(result)

            except EOFError:
                print("\nBye!")
                break
    except KeyboardInterrupt:
        print("\nBye!")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Sorting Code Helper")
    p.add_argument("--problem", type=str, default=None,
                   help="Problem description (one-shot mode)")
    p.add_argument("--prompt", type=str, default="",
                   help="Optional partial code to continue from")
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--checkpoint", type=str, default="best.pt")
    p.add_argument("--show_examples", action="store_true",
                   help="Print dataset examples and exit")
    p.add_argument("--algorithm", type=str, default=None,
                   help="Filter examples by algorithm name (used with --show_examples)")
    return p.parse_args()


def main():
    args = parse_args()

    # Dataset browser — no model needed
    if args.show_examples:
        show_examples(args.algorithm)
        return

    # Load model
    helper = SortingHelper(checkpoint_dir=args.checkpoint_dir)
    loaded = helper.load(checkpoint=args.checkpoint)

    if not loaded:
        print(
            f"[warning] No trained checkpoint found in '{args.checkpoint_dir}'.\n"
            "          Run `python train.py` first to train the model.\n"
            "          Falling back to dataset examples only.\n"
        )
        if args.problem:
            print("Use --show_examples to browse the dataset without a trained model.")
        else:
            show_examples()
        return

    print(f"Model loaded from {os.path.join(args.checkpoint_dir, args.checkpoint)}")
    print(f"Device: {helper.device}")

    # One-shot mode
    if args.problem:
        result = helper.complete(
            problem=args.problem,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(result)
        return

    # Interactive REPL
    repl(helper, max_tokens=args.max_tokens, temperature=args.temperature)


if __name__ == "__main__":
    main()
