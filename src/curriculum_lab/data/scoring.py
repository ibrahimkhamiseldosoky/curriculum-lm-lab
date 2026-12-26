"""Stage 4 helpers: score story difficulty with a frozen reference model.

A story is scored independently of other stories. Its tokens are t[0..L-1]
(ending with EOS), and its targets are t[1..L-1]. Window 0 gives at most
``context_length`` targets; longer stories continue in further windows that
start inside the same story. A window never crosses a story boundary.

Story difficulty = mean next-token negative log-likelihood (nats per scored
token) under the frozen reference model.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def story_windows(length: int, context_length: int) -> List[Tuple[int, int]]:
    """Token ranges ``[start, end)`` scored for one story of ``length`` tokens.

    Each window has at most ``context_length`` targets (``end - start - 1``).
    The first token of a window is context only.
    """
    length = int(length)
    context_length = int(context_length)
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if length < 2:
        raise ValueError(f"A story needs at least 2 tokens (one target); got {length}")
    return [
        (start, min(length, start + context_length + 1))
        for start in range(0, length - 1, context_length)
    ]


@torch.no_grad()
def score_stories_mean_nll(
    model: torch.nn.Module,
    tokens: np.ndarray,
    offsets: np.ndarray,
    device,
    batch_size: int = 128,
    autocast_ctx: Optional[Callable] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    progress_every: int = 100000,
) -> np.ndarray:
    """Mean NLL per scored token for every story, in story-index order.

    ``tokens`` is a flat 1-D token array and ``offsets`` gives cumulative story
    offsets (length = num_stories + 1). Runs in eval mode (dropout off), with
    no gradients, in float32 cross-entropy summed over tokens. Stories are
    processed in length-sorted order only to reduce padding; each story score
    depends only on that story's tokens.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    if offsets.ndim != 1 or len(offsets) < 2:
        raise ValueError("offsets must be a 1-D array with at least two entries")
    if int(offsets[0]) != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError("offsets must start at 0 and be non-decreasing")
    lengths = np.diff(offsets)
    n_stories = int(len(lengths))
    if n_stories == 0:
        return np.zeros(0, dtype=np.float64)
    if np.any(lengths < 2):
        raise ValueError("Every story needs at least 2 tokens (one target)")
    if int(offsets[-1]) > len(tokens):
        raise ValueError("offsets go beyond the token array")

    context_length = int(model.config.context_length)
    vocab_size = int(model.config.vocab_size)
    batch_size = max(1, int(batch_size))
    scores = np.empty(n_stories, dtype=np.float64)
    order = np.argsort(lengths, kind="stable")

    was_training = model.training
    model.eval()
    try:
        chunk_stories = max(batch_size, 64)
        for c0 in range(0, n_stories, chunk_stories):
            story_ids = order[c0 : c0 + chunk_stories]
            rows: List[Tuple[int, np.ndarray]] = []
            for local_index, story_id in enumerate(story_ids):
                story_len = int(lengths[story_id])
                start_tok = int(offsets[story_id])
                story = tokens[start_tok : start_tok + story_len]
                for start, end in story_windows(story_len, context_length):
                    rows.append((local_index, np.asarray(story[start:end], dtype=np.int64)))
            nll = np.zeros(len(story_ids), dtype=np.float64)
            n_targets = np.zeros(len(story_ids), dtype=np.int64)
            for r0 in range(0, len(rows), batch_size):
                batch = rows[r0 : r0 + batch_size]
                lens = np.array([len(row) for _, row in batch], dtype=np.int64)
                # Pad to fixed width classes (multiples of 32) so the GPU sees
                # only a few tensor shapes; a new shape costs ~0.4 s warm-up.
                # Never pad past the model context length.
                width = min(((int(lens.max()) - 1 + 31) // 32) * 32, context_length)
                x = np.zeros((len(batch), width), dtype=np.int64)
                y = np.full((len(batch), width), -100, dtype=np.int64)
                for i, (_, row) in enumerate(batch):
                    x[i, : len(row) - 1] = row[:-1]
                    y[i, : len(row) - 1] = row[1:]
                x_t = torch.from_numpy(x).to(device)
                y_t = torch.from_numpy(y).to(device)
                if autocast_ctx is not None:
                    with autocast_ctx():
                        logits, _ = model(x_t)
                else:
                    logits, _ = model(x_t)
                # Attribute each row's NLL sum to its story. Rows are in the
                # same order as the batch, so split by row token counts.
                per_token = F.cross_entropy(
                    logits.float().reshape(-1, vocab_size),
                    y_t.reshape(-1),
                    reduction="none",
                    ignore_index=-100,
                )
                per_row = per_token.reshape(len(batch), width).sum(dim=1)
                per_row = per_row.detach().cpu().numpy().astype(np.float64)
                for i, (local_index, _) in enumerate(batch):
                    nll[local_index] += float(per_row[i])
                    n_targets[local_index] += int(lens[i] - 1)
            if np.any(n_targets <= 0):
                raise RuntimeError("A story produced zero scored targets")
            scores[story_ids] = nll / n_targets.astype(np.float64)
            done = min(n_stories, c0 + len(story_ids))
            if progress is not None and (done % progress_every < chunk_stories or done == n_stories):
                progress(done, n_stories)
    finally:
        if was_training:
            model.train()
    return scores


def assign_difficulty_buckets(
    block_difficulty: np.ndarray,
    num_buckets: int = 10,
    prefix: str = "bucket_",
) -> Dict[str, np.ndarray]:
    """Split blocks into equal-count difficulty buckets by rank.

    Sorts block IDs by (difficulty, block index) and cuts the sorted order
    into ``num_buckets`` groups of near-equal size. Bucket 0 is the easiest.
    Every block appears in exactly one bucket, and the map is deterministic.
    """
    values = np.asarray(block_difficulty, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("block_difficulty must be a non-empty 1-D array")
    if not np.all(np.isfinite(values)):
        raise ValueError("block_difficulty contains non-finite values")
    num_buckets = int(num_buckets)
    if num_buckets < 2:
        raise ValueError("num_buckets must be at least 2")
    if num_buckets > values.size:
        raise ValueError("num_buckets cannot exceed the number of blocks")
    order = np.argsort(values, kind="stable")
    buckets: Dict[str, np.ndarray] = {}
    for index, ids in enumerate(np.array_split(order, num_buckets)):
        buckets[f"{prefix}{index:02d}"] = np.sort(ids.astype(np.int32))
    return buckets
