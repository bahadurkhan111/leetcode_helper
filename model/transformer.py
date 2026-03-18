"""
GPT-style decoder-only transformer for the sorting code helper.

Architecture overview
---------------------
SortingCodeTransformer
  ├── token embedding     (vocab_size → d_model)
  ├── positional embedding (max_seq_len → d_model)
  ├── N × TransformerBlock
  │     ├── CausalSelfAttention  (multi-head, causal mask)
  │     └── FeedForward          (d_model → 4*d_model → d_model, GELU)
  ├── final LayerNorm
  └── lm_head              (d_model → vocab_size)

The model is trained with a standard next-token prediction (cross-entropy) loss.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TransformerConfig:
    vocab_size: int = 256          # set after tokenizer is built
    max_seq_len: int = 512         # maximum context length
    d_model: int = 128             # embedding / hidden dimension
    n_heads: int = 4               # number of attention heads
    n_layers: int = 4              # number of transformer blocks
    d_ff: int = 512                # feed-forward inner dimension (usually 4 × d_model)
    dropout: float = 0.1
    pad_id: int = 0                # padding token id (used to mask loss)

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal (lower-triangular) mask.
    Each token can only attend to itself and previous tokens.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model

        # Fused Q, K, V projection
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Causal mask – registered as a buffer so it moves with the model
        mask = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len))
        self.register_buffer("mask", mask.view(1, 1, cfg.max_seq_len, cfg.max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, d_model

        # Project to Q, K, V
        qkv = self.qkv(x)                              # (B, T, 3C)
        q, k, v = qkv.split(self.d_model, dim=-1)      # each (B, T, C)

        # Reshape to (B, n_heads, T, d_head)
        def reshape(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # Scaled dot-product attention with causal mask
        scale = 1.0 / math.sqrt(self.d_head)
        attn = (q @ k.transpose(-2, -1)) * scale       # (B, n_heads, T, T)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Aggregate values
        out = attn @ v                                  # (B, n_heads, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network:  Linear → GELU → Linear → Dropout
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Single transformer block: pre-LN self-attention + pre-LN feed-forward.
    Pre-LayerNorm (before each sub-layer) is more stable to train.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class SortingCodeTransformer(nn.Module):
    """
    GPT-style decoder-only transformer fine-tuned for Python sorting code.

    Forward pass returns the raw logits (B, T, vocab_size).
    Use `compute_loss` to get the cross-entropy loss for training.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.n_layers)])

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Tie input and output embeddings (reduces parameters, standard in LMs)
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (B, T) long tensor of token IDs

        Returns:
            logits: (B, T, vocab_size)
        """
        B, T = input_ids.shape
        assert T <= self.cfg.max_seq_len, (
            f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}"
        )

        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)
        x = self.emb_drop(self.token_emb(input_ids) + self.pos_emb(pos))
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute next-token prediction cross-entropy loss.

        If targets is None, targets are derived by shifting input_ids by 1
        (standard LM training).  Padding positions (pad_id) are ignored.

        Args:
            input_ids: (B, T)
            targets:   (B, T) or None

        Returns:
            scalar loss tensor
        """
        logits = self.forward(input_ids)   # (B, T, V)

        if targets is None:
            # Shift: predict token[t+1] from token[t]
            targets = input_ids[:, 1:].contiguous()
            logits = logits[:, :-1, :].contiguous()

        loss = F.cross_entropy(
            logits.view(-1, self.cfg.vocab_size),
            targets.view(-1),
            ignore_index=self.cfg.pad_id,
        )
        return loss

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 40,
        end_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate new tokens given a prompt.

        Args:
            prompt_ids:     (1, T) long tensor
            max_new_tokens: how many tokens to generate
            temperature:    sampling temperature (lower = more deterministic)
            top_k:          keep only the top-k logits before sampling
            end_id:         stop generation when this token is produced

        Returns:
            (1, T + new_tokens) long tensor
        """
        self.eval()
        ids = prompt_ids.clone()

        for _ in range(max_new_tokens):
            # Crop context if needed
            context = ids[:, -self.cfg.max_seq_len:]
            logits = self.forward(context)          # (1, T, V)
            logits = logits[:, -1, :] / temperature # (1, V)

            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (1, 1)
            ids = torch.cat([ids, next_id], dim=1)

            if end_id is not None and next_id.item() == end_id:
                break

        return ids

    # ------------------------------------------------------------------
    # Parameter count utility
    # ------------------------------------------------------------------

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = TransformerConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    model = SortingCodeTransformer(cfg)
    print(f"Parameters: {model.num_parameters():,}")

    dummy = torch.randint(0, 128, (2, 32))
    logits = model(dummy)
    print(f"Logits shape: {logits.shape}")   # (2, 32, 128)

    loss = model.compute_loss(dummy)
    print(f"Loss: {loss.item():.4f}")

    gen = model.generate(dummy[:1, :5], max_new_tokens=10)
    print(f"Generated shape: {gen.shape}")   # (1, 15)
