"""Causal multi-head self-attention (implemented from scratch)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a strict causal mask.

    Position t can attend only to positions <= t. The mask is an additive
    -inf mask applied to the upper triangle of the attention scores.
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        head_dim: int,
        context_length: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        if n_head * head_dim != n_embd:
            raise ValueError(f"n_head * head_dim ({n_head} * {head_dim}) must equal n_embd ({n_embd})")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = head_dim
        self.dropout = dropout

        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        # True = allowed position (lower triangle including diagonal).
        self.register_buffer("causal_mask", mask.view(1, 1, context_length, context_length), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T > self.causal_mask.shape[-1]:
            raise ValueError(f"Sequence length {T} exceeds context length {self.causal_mask.shape[-1]}")
        qkv = self.qkv(x)
        qkv = qkv.view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, T, hd)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        allowed = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        y = torch.matmul(attn, v)  # (B, H, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y
