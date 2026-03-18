"""
Training script for the SortingCodeTransformer.

Usage
-----
    python train.py                          # train with defaults
    python train.py --epochs 50 --lr 3e-4   # custom hyper-parameters
    python train.py --checkpoint checkpoints/best.pt  # resume

Checkpoints are saved to ./checkpoints/ after each epoch if the validation
loss improves, and always at the final epoch.
"""

import argparse
import math
import os
import random
import time
import json
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from data.sorting_dataset import build_corpus, get_train_val_split
from data.build_dataset import build as build_expanded_corpus
from tokenizer import CharTokenizer
from model.transformer import SortingCodeTransformer, TransformerConfig


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SortingCodeDataset(Dataset):
    """
    Strided-window dataset over a tokenised corpus.
    stride=seq_len means non-overlapping chunks, keeping the dataset
    small enough to train quickly on CPU.
    """

    def __init__(self, token_ids: List[int], seq_len: int, stride: int = None):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len
        self.n = max(0, (len(self.data) - seq_len - 1) // self.stride + 1)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = self.data[start: start + self.seq_len + 1]
        # Pad if the last chunk is short
        if len(chunk) < self.seq_len + 1:
            pad = torch.zeros(self.seq_len + 1 - len(chunk), dtype=torch.long)
            chunk = torch.cat([chunk, pad])
        return chunk[:-1], chunk[1:]


def collate_pad(batch, pad_id: int):
    """Pad sequences in a batch to the same length."""
    inputs, targets = zip(*batch)
    max_len = max(x.size(0) for x in inputs)
    inp_padded = torch.stack([
        torch.cat([x, torch.full((max_len - x.size(0),), pad_id, dtype=torch.long)])
        for x in inputs
    ])
    tgt_padded = torch.stack([
        torch.cat([t, torch.full((max_len - t.size(0),), pad_id, dtype=torch.long)])
        for t in targets
    ])
    return inp_padded, tgt_padded


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine decay with linear warm-up."""
    if step < warmup_steps:
        return max_lr * step / max_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model, loader, device, pad_id) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for inp, tgt in loader:
        inp, tgt = inp.to(device), tgt.to(device)
        logits = model(inp)
        loss = nn.functional.cross_entropy(
            logits.view(-1, model.cfg.vocab_size),
            tgt.view(-1),
            ignore_index=pad_id,
            reduction="sum",
        )
        mask = tgt != pad_id
        total_loss += loss.item()
        total_tokens += mask.sum().item()
    return total_loss / max(total_tokens, 1)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    tok_path = os.path.join(args.checkpoint_dir, "tokenizer.json")

    # Build expanded corpus (handcrafted + TheAlgorithms downloads)
    full_corpus, all_entries = build_expanded_corpus(verbose=False)

    # Train/val split on entries (85/15)
    random.seed(42)
    shuffled = all_entries[:]
    random.shuffle(shuffled)
    split = max(1, int(len(shuffled) * 0.85))
    train_entries = shuffled[:split]
    val_entries = shuffled[split:]

    def entries_to_corpus(entries):
        parts = [f"<|problem|>{e['problem']}<|code|>{e['solution']}<|end|>" for e in entries]
        return "\n".join(parts)

    train_corpus = entries_to_corpus(train_entries)
    val_corpus = entries_to_corpus(val_entries)

    if os.path.exists(tok_path) and not args.reset_tokenizer:
        tokenizer = CharTokenizer.load(tok_path)
        print(f"Loaded tokenizer from {tok_path}  (vocab_size={tokenizer.vocab_size})")
    else:
        tokenizer = CharTokenizer()
        tokenizer.build_from_corpus(full_corpus)
        tokenizer.save(tok_path)
        print(f"Built tokenizer  (vocab_size={tokenizer.vocab_size})")

    train_ids = tokenizer.encode(train_corpus)
    val_ids = tokenizer.encode(val_corpus)
    print(f"Train tokens: {len(train_ids):,}  |  Val tokens: {len(val_ids):,}")

    seq_len = args.seq_len
    train_ds = SortingCodeDataset(train_ids, seq_len)
    val_ds = SortingCodeDataset(val_ids, seq_len)

    from functools import partial
    _collate = partial(collate_pad, pad_id=tokenizer.pad_id)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=_collate, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=_collate, drop_last=False,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        pad_id=tokenizer.pad_id,
    )
    model = SortingCodeTransformer(cfg).to(device)
    print(f"Model parameters: {model.num_parameters():,}")

    # Optionally resume from checkpoint
    start_epoch = 0
    best_val_loss = float("inf")
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0)
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"Resumed from {args.checkpoint}  (epoch={start_epoch})")

    # ------------------------------------------------------------------
    # Optimiser
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr,
        betas=(0.9, 0.95), weight_decay=0.1,
    )

    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    step = 0
    history = []

    for epoch in range(start_epoch, start_epoch + args.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for inp, tgt in train_loader:
            inp, tgt = inp.to(device), tgt.to(device)

            # Update learning rate
            lr = get_lr(step, warmup_steps, total_steps, args.lr, args.lr * 0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad()
            logits = model(inp)
            loss = nn.functional.cross_entropy(
                logits.view(-1, cfg.vocab_size),
                tgt.view(-1),
                ignore_index=tokenizer.pad_id,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            step += 1

        avg_train_loss = epoch_loss / max(1, len(train_loader))
        val_loss = evaluate(model, val_loader, device, tokenizer.pad_id) if val_ids else avg_train_loss
        elapsed = time.time() - t0

        record = {
            "epoch": epoch + 1,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": round(lr, 6),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(record)
        print(
            f"Epoch {epoch + 1:3d}/{start_epoch + args.epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"lr={lr:.2e} | "
            f"{elapsed:.1f}s"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(args.checkpoint_dir, "best.pt")
            torch.save(
                {"model": model.state_dict(), "cfg": cfg, "epoch": epoch + 1, "val_loss": val_loss},
                ckpt_path,
            )
            print(f"  -> Saved best checkpoint to {ckpt_path}")

    # Always save the final model
    final_path = os.path.join(args.checkpoint_dir, "final.pt")
    torch.save(
        {"model": model.state_dict(), "cfg": cfg, "epoch": start_epoch + args.epochs, "val_loss": val_loss},
        final_path,
    )
    print(f"\nTraining complete.  Final model saved to {final_path}")

    # Save training history
    hist_path = os.path.join(args.checkpoint_dir, "history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {hist_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train the SortingCodeTransformer")

    # Training hyper-parameters
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seq_len", type=int, default=256)

    # Model hyper-parameters
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)

    # I/O
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to a .pt file to resume training from")
    p.add_argument("--reset_tokenizer", action="store_true",
                   help="Rebuild the tokenizer even if one is cached")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
