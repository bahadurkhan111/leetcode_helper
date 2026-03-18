"""
Build the expanded sorting dataset by combining:
  1. Hand-crafted examples (sorting_dataset.py)
  2. TheAlgorithms/Python sorting implementations (raw_downloads/)

Outputs data/expanded_corpus.txt  – the full text used for training.
"""

import os
import re
import json

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw_downloads")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "expanded_corpus.txt")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clean_source(code: str) -> str:
    """
    Light cleaning of downloaded source files:
    - Strip trailing whitespace on each line
    - Collapse 3+ consecutive blank lines to 2
    - Remove 'if __name__ == "__main__"' test blocks (keep code clean)
    """
    lines = [l.rstrip() for l in code.splitlines()]

    # Remove __main__ block
    filtered = []
    in_main = False
    for line in lines:
        if re.match(r'^if __name__\s*==\s*["\']__main__["\']', line):
            in_main = True
        if not in_main:
            filtered.append(line)
        if in_main and line.strip() == "" and filtered:
            in_main = False  # end of main block at blank line

    # Collapse excess blank lines
    result = []
    blank_count = 0
    for line in filtered:
        if line.strip() == "":
            blank_count += 1
            if blank_count <= 2:
                result.append(line)
        else:
            blank_count = 0
            result.append(line)

    return "\n".join(result).strip()


def file_to_entry(path: str) -> dict:
    """Convert a raw .py file into a dataset entry."""
    with open(path) as f:
        raw = f.read()

    name = os.path.splitext(os.path.basename(path))[0]
    # e.g. "bubble_sort" -> "Bubble Sort"
    pretty = name.replace("_", " ").title()
    problem = f"Python implementation of {pretty} algorithm."

    solution = clean_source(raw)
    return {
        "id": name,
        "algorithm": name,
        "difficulty": "medium",
        "problem": problem,
        "solution": solution,
        "source": "TheAlgorithms/Python",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build(verbose: bool = True):
    from data.sorting_dataset import SORTING_EXAMPLES, build_corpus

    entries = []

    # 1. Hand-crafted examples
    for ex in SORTING_EXAMPLES:
        entries.append({
            "id": ex["id"],
            "algorithm": ex["algorithm"],
            "difficulty": ex["difficulty"],
            "problem": ex["problem"],
            "solution": ex["solution"],
            "source": "handcrafted",
        })

    # 2. TheAlgorithms raw files
    if os.path.isdir(RAW_DIR):
        py_files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".py"))
        for fname in py_files:
            path = os.path.join(RAW_DIR, fname)
            try:
                entry = file_to_entry(path)
                if len(entry["solution"]) > 50:   # skip near-empty files
                    entries.append(entry)
            except Exception as e:
                if verbose:
                    print(f"  skip {fname}: {e}")

    # Build corpus text: each entry formatted as <|problem|>...<|code|>...<|end|>
    parts = []
    for ex in entries:
        text = f"<|problem|>{ex['problem']}<|code|>{ex['solution']}<|end|>"
        parts.append(text)

    corpus = "\n".join(parts)

    with open(OUTPUT_FILE, "w") as f:
        f.write(corpus)

    if verbose:
        sources = {}
        for e in entries:
            sources[e["source"]] = sources.get(e["source"], 0) + 1
        print(f"Total examples : {len(entries)}")
        for src, count in sorted(sources.items()):
            print(f"  {src:20s}: {count}")
        print(f"Corpus chars   : {len(corpus):,}")
        print(f"Saved to       : {OUTPUT_FILE}")

    return corpus, entries


if __name__ == "__main__":
    build()
