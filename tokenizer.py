"""
Character-level tokenizer for the sorting code helper.

Special tokens:
    <|problem|>  – marks the start of a problem description
    <|code|>     – separates problem from code
    <|end|>      – end of a complete example
    <|pad|>      – padding token
    <|unk|>      – unknown character
"""

import json
import os
from typing import List, Optional

SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|problem|>", "<|code|>", "<|end|>"]

PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
PROBLEM_TOKEN = "<|problem|>"
CODE_TOKEN = "<|code|>"
END_TOKEN = "<|end|>"


class CharTokenizer:
    """
    Character-level tokenizer that treats every unique character as a token,
    plus a small set of special tokens for structure.
    """

    def __init__(self):
        self.char_to_idx: dict = {}
        self.idx_to_char: dict = {}
        self.vocab_size: int = 0

    # ------------------------------------------------------------------
    # Build / save / load
    # ------------------------------------------------------------------

    def build_from_corpus(self, corpus: str) -> None:
        """
        Build the vocabulary from a raw text corpus.
        Special tokens are always added first so their indices are stable.
        """
        # Start with special tokens
        vocab = list(SPECIAL_TOKENS)

        # Add every unique character found in the corpus
        for ch in sorted(set(corpus)):
            # Skip characters that are already represented by a special token
            if ch not in vocab:
                vocab.append(ch)

        self.char_to_idx = {tok: i for i, tok in enumerate(vocab)}
        self.idx_to_char = {i: tok for i, tok in enumerate(vocab)}
        self.vocab_size = len(vocab)

    def save(self, path: str) -> None:
        """Persist the vocabulary to a JSON file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "char_to_idx": self.char_to_idx,
                    "vocab_size": self.vocab_size,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        """Load a vocabulary from a JSON file."""
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        tok.char_to_idx = data["char_to_idx"]
        tok.idx_to_char = {int(i): ch for ch, i in tok.char_to_idx.items()}
        tok.vocab_size = data["vocab_size"]
        return tok

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def encode(self, text: str) -> List[int]:
        """
        Encode a string into a list of integer token IDs.

        Special tokens embedded in the text (e.g. "<|code|>") are matched
        first so they are never split into individual characters.
        """
        unk_id = self.char_to_idx.get(UNK_TOKEN, 1)
        tokens: List[int] = []
        i = 0
        while i < len(text):
            matched = False
            # Try to match a special token at this position
            for special in SPECIAL_TOKENS:
                if text[i:i + len(special)] == special:
                    tokens.append(self.char_to_idx[special])
                    i += len(special)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                tokens.append(self.char_to_idx.get(ch, unk_id))
                i += 1
        return tokens

    def decode(self, token_ids: List[int], skip_special: bool = False) -> str:
        """
        Decode a list of token IDs back to a string.

        Args:
            token_ids:     List of integer IDs.
            skip_special:  If True, drop special tokens from the output.
        """
        parts = []
        special_ids = {self.char_to_idx[t] for t in SPECIAL_TOKENS if t in self.char_to_idx}
        for idx in token_ids:
            tok = self.idx_to_char.get(idx, UNK_TOKEN)
            if skip_special and idx in special_ids:
                continue
            parts.append(tok)
        return "".join(parts)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def pad_id(self) -> int:
        return self.char_to_idx[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.char_to_idx[UNK_TOKEN]

    @property
    def problem_id(self) -> int:
        return self.char_to_idx[PROBLEM_TOKEN]

    @property
    def code_id(self) -> int:
        return self.char_to_idx[CODE_TOKEN]

    @property
    def end_id(self) -> int:
        return self.char_to_idx[END_TOKEN]

    def format_example(self, problem: str, solution: Optional[str] = None) -> str:
        """
        Format a (problem, solution) pair into the model's expected text format.
        If solution is None, returns only the prompt prefix for inference.
        """
        prompt = f"{PROBLEM_TOKEN}{problem}{CODE_TOKEN}"
        if solution is not None:
            return f"{prompt}{solution}{END_TOKEN}"
        return prompt

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from data.sorting_dataset import build_corpus

    corpus = build_corpus()
    tok = CharTokenizer()
    tok.build_from_corpus(corpus)
    print(tok)

    sample = tok.format_example(
        problem="Implement bubble sort.",
        solution="def bubble_sort(arr):\n    return sorted(arr)\n",
    )
    ids = tok.encode(sample)
    recovered = tok.decode(ids)
    assert recovered == sample, "Round-trip encoding failed!"
    print("Round-trip test passed.")
    print(f"Sample encoded length: {len(ids)} tokens")
