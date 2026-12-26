"""Decoder-only GPT-style Transformer: pre-LayerNorm, GELU, learned positions, tied embeddings."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention


@dataclass
class GPTConfig:
    vocab_size: int = 8000
    n_layer: int = 6
    n_head: int = 5
    n_embd: int = 320
    mlp_dim: int = 1280
    context_length: int = 512
    activation: str = "gelu_tanh"
    norm_eps: float = 1.0e-5
    tie_weights: bool = True
    dropout: float = 0.0
    bias: bool = False
    init_std: float = 0.02
    init_residual_scaled: bool = True

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GPTConfig":
        init = d.get("init", {}) if isinstance(d.get("init"), dict) else {}
        kwargs = dict(
            vocab_size=int(d["vocab_size"]),
            n_layer=int(d["n_layer"]),
            n_head=int(d["n_head"]),
            n_embd=int(d["n_embd"]),
            mlp_dim=int(d["mlp_dim"]),
            context_length=int(d["context_length"]),
            activation=str(d.get("activation", "gelu_tanh")),
            norm_eps=float(d.get("norm_eps", 1.0e-5)),
            tie_weights=bool(d.get("tie_weights", True)),
            dropout=float(d.get("dropout", 0.0)),
            bias=bool(d.get("bias", False)),
            init_std=float(init.get("std", d.get("init_std", 0.02))),
            init_residual_scaled=bool(init.get("residual_projection_scaled", d.get("init_residual_scaled", True))),
        )
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["head_dim"] = self.head_dim
        return d


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.mlp_dim, bias=config.bias)
        self.act = nn.GELU(approximate="tanh") if config.activation == "gelu_tanh" else nn.GELU()
        self.c_proj = nn.Linear(config.mlp_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LayerNorm Transformer block with residual connections."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
        self.attn = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            head_dim=config.head_dim,
            context_length=config.context_length,
            dropout=config.dropout,
            bias=config.bias,
        )
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.context_length, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights_basic)

    def _init_weights_basic(self, module: nn.Module) -> None:
        # The tied LM head shares its weight tensor with wte; initialize each
        # unique parameter tensor only once.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            seen = getattr(self, "_basic_init_seen", None)
            if seen is None:
                seen = set()
                self._basic_init_seen = seen
            if id(module.weight) not in seen:
                seen.add(id(module.weight))
                nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    @torch.no_grad()
    def init_weights(self, generator: Optional[torch.Generator] = None, std: Optional[float] = None) -> None:
        """Deterministic GPT-2 style initialization.

        Pass a CPU generator seeded with the run seed so that all arms in one
        seed group start from identical weights.
        """
        std = self.config.init_std if std is None else float(std)
        seen_weights = set()
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                # Tied parameters (wte.weight == lm_head.weight) share storage;
                # initialize each unique tensor once, in module order.
                if id(module.weight) not in seen_weights:
                    seen_weights.add(id(module.weight))
                    nn.init.normal_(module.weight, mean=0.0, std=std, generator=generator)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        if self.config.tie_weights:
            self.lm_head.weight = self.wte.weight
        if self.config.init_residual_scaled:
            scale = std / math.sqrt(2.0 * self.config.n_layer)
            for block in self.blocks:
                nn.init.normal_(block.attn.proj.weight, mean=0.0, std=scale, generator=generator)
                nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=scale, generator=generator)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        seen = set()
        total = 0
        embedding_names = {"wte.weight", "wpe.weight"}
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if exclude_embeddings and name in embedding_names:
                continue
            total += p.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ):
        B, T = idx.shape
        if T > self.config.context_length:
            raise ValueError(f"Sequence length {T} exceeds context length {self.config.context_length}")
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
        return logits, loss
