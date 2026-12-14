"""Decoder-only Transformer and synthetic next-token batches."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attention_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attention_out = nn.Linear(d_model, d_model)
        self.feed_forward_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.reshape(batch, length, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + self.attention_out(attended)
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class DecoderTransformer(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        if vocab_size < 2 or min(seq_len, d_model, n_heads, n_layers) < 1:
            raise ValueError("Decoder dimensions must be positive and vocab_size must be at least two")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(seq_len, d_model)
        self.blocks = nn.Sequential(*(DecoderBlock(d_model, n_heads) for _ in range(n_layers)))
        self.final_norm = nn.LayerNorm(d_model)
        self.language_model_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.size(1)
        if length > self.position_embedding.num_embeddings:
            raise ValueError("Token sequence exceeds the configured sequence length")
        positions = self.position_embedding.weight[:length]
        hidden = self.token_embedding(tokens) + positions
        return self.language_model_head(self.final_norm(self.blocks(hidden)))


def prepare_batches(vocab_size, seq_len, batch_size, steps, seed, rank, device):
    rng = torch.Generator().manual_seed(seed + 1 + rank)
    positions = torch.arange(seq_len + 1)
    batches = []
    fingerprint = hashlib.sha256()
    for _ in range(steps):
        # The first two tokens determine the stride used by the rest of the sequence.
        start = torch.randint(vocab_size, (batch_size, 1), generator=rng)
        stride = torch.randint(1, vocab_size, (batch_size, 1), generator=rng)
        sequence = (start + stride * positions) % vocab_size
        inputs = sequence[:, :-1].contiguous()
        targets = sequence[:, 1:].contiguous()
        fingerprint.update(memoryview(inputs.numpy()))
        fingerprint.update(memoryview(targets.numpy()))
        batches.append((inputs.to(device), targets.to(device)))
    return batches, fingerprint.hexdigest()
