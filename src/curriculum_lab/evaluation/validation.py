"""Held-out next-token cross-entropy evaluation."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..data.pack import PackedBlocks


def select_eval_indices(num_blocks: int, max_blocks: Optional[int]) -> np.ndarray:
    """Deterministic, evenly spaced block subset (all blocks if max_blocks is None)."""
    if max_blocks is None or max_blocks >= num_blocks:
        return np.arange(num_blocks, dtype=np.int64)
    if max_blocks <= 0:
        raise ValueError("max_blocks must be positive or None")
    idx = np.linspace(0, num_blocks - 1, num=int(max_blocks))
    return np.unique(np.round(idx).astype(np.int64))


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    blocks: PackedBlocks,
    device,
    batch_size: int = 32,
    autocast_ctx=None,
    max_blocks: Optional[int] = None,
    indices: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Token-weighted mean cross-entropy over held-out blocks.

    Returns loss, perplexity (exp(loss)), tokens and blocks evaluated.
    """
    if indices is None:
        indices = select_eval_indices(blocks.num_blocks, max_blocks)
    else:
        indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("No blocks to evaluate")

    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    vocab_size = model.config.vocab_size
    try:
        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            x, y = blocks.get_batch(batch_ids, device=device)
            if autocast_ctx is not None:
                with autocast_ctx():
                    logits, _ = model(x)
            else:
                logits, _ = model(x)
            loss_sum = F.cross_entropy(
                logits.float().reshape(-1, vocab_size), y.reshape(-1), reduction="sum"
            )
            total_loss_sum += float(loss_sum.item())
            total_tokens += int(y.numel())
    finally:
        if was_training:
            model.train()

    mean_loss = total_loss_sum / max(total_tokens, 1)
    return {
        "loss": mean_loss,
        "perplexity": float(math.exp(min(mean_loss, 100.0))),
        "tokens_evaluated": int(total_tokens),
        "blocks_evaluated": int(len(indices)),
    }
