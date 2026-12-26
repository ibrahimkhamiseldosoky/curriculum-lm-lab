"""Block difficulty aggregation from story-level difficulty scores.

Decision, fixed before Stage 4:

A block has ``block_len = context_length + 1`` tokens cut from the continuous
stream of concatenated stories. Its training targets are ``block[1:]`` (the
last ``context_length`` tokens of the block). Target position ``p`` (0-based
block position 1..context_length) is the global token
``block_index * block_len + p`` and belongs to the story whose token range
contains it. Block position 0 is an input only and gets weight 0.

Block difficulty is the target-token-weighted average of the difficulty scores
of the stories that own those target positions. Every target position has
exactly one owner, so the weights of a block sum to ``context_length``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def target_story_weights_from_arrays(
    num_blocks: int,
    block_len: int,
    ptr: np.ndarray,
    story_ids: np.ndarray,
    overlap_tokens: np.ndarray,
    story_offsets: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Count, for each block, the target positions owned by each overlapping story.

    Input arrays are the saved block-to-story map (``ptr``, ``story_ids``,
    ``overlap_tokens``) plus cumulative story token offsets. Pairs with zero
    target positions are removed; the returned ``ptr`` indexes the kept pairs
    per block.
    """
    ptr = np.asarray(ptr, dtype=np.int64)
    story_ids = np.asarray(story_ids, dtype=np.int64)
    overlap_tokens = np.asarray(overlap_tokens, dtype=np.int64)
    story_offsets = np.asarray(story_offsets, dtype=np.int64)
    num_blocks = int(num_blocks)
    block_len = int(block_len)
    if len(ptr) != num_blocks + 1:
        raise ValueError(f"ptr length {len(ptr)} != num_blocks + 1 ({num_blocks + 1})")
    counts = np.diff(ptr)
    if counts.min(initial=0) < 0:
        raise ValueError("ptr must be non-decreasing")
    if len(story_ids) != len(overlap_tokens) or len(story_ids) != int(counts.sum()):
        raise ValueError("story_ids/overlap_tokens do not match ptr")
    if len(story_offsets) < 2:
        raise ValueError("story_offsets must contain at least one story")
    if story_ids.size and (story_ids.min() < 0 or story_ids.max() >= len(story_offsets) - 1):
        raise ValueError("story_ids out of range")

    block_idx = np.repeat(np.arange(num_blocks, dtype=np.int64), counts)
    story_start = story_offsets[story_ids]
    story_end = story_offsets[story_ids + 1]
    b_start = block_idx * block_len
    # Target positions are global tokens [b_start + 1, b_start + block_len).
    lo = np.maximum(b_start + 1, story_start)
    hi = np.minimum(b_start + block_len, story_end)
    weights = np.maximum(hi - lo, 0)
    if np.any(weights > overlap_tokens):
        raise ValueError("target weight exceeds overlap_tokens")

    keep = weights > 0
    block_idx = block_idx[keep]
    story_ids = story_ids[keep]
    weights = weights[keep]
    out_ptr = np.zeros(num_blocks + 1, dtype=np.int64)
    np.cumsum(np.bincount(block_idx, minlength=num_blocks), out=out_ptr[1:])
    return {
        "ptr": out_ptr,
        "story_ids": story_ids.astype(np.int32),
        "target_tokens": weights.astype(np.int32),
    }


def target_story_weights_for_split(processed_dir: Path, split: str) -> Dict[str, np.ndarray]:
    """Load the saved map for one split and build the target-position weights."""
    processed_dir = Path(processed_dir)
    meta: Dict[str, Any] = json.loads((processed_dir / f"{split}_blocks_meta.json").read_text(encoding="utf-8"))
    saved = np.load(processed_dir / f"{split}_blocks_stories.npz")
    offsets = np.load(processed_dir / f"{split}_stories.npy")
    return target_story_weights_from_arrays(
        num_blocks=int(meta["num_blocks"]),
        block_len=int(meta["block_len"]),
        ptr=saved["ptr"],
        story_ids=saved["story_ids"],
        overlap_tokens=saved["overlap_tokens"],
        story_offsets=offsets,
    )


def block_difficulty_from_story_scores(
    story_scores: np.ndarray,
    ptr: np.ndarray,
    story_ids: np.ndarray,
    target_tokens: np.ndarray,
    num_blocks: int = None,
) -> np.ndarray:
    """Target-token-weighted mean story score for each block."""
    scores = np.asarray(story_scores, dtype=np.float64)
    ptr = np.asarray(ptr, dtype=np.int64)
    story_ids = np.asarray(story_ids, dtype=np.int64)
    weights = np.asarray(target_tokens, dtype=np.float64)
    if ptr.ndim != 1 or len(ptr) < 2:
        raise ValueError("ptr must be a 1-D array with at least two entries")
    n_blocks = int(num_blocks) if num_blocks is not None else len(ptr) - 1
    if len(ptr) != n_blocks + 1:
        raise ValueError(f"ptr length {len(ptr)} != num_blocks + 1 ({n_blocks + 1})")
    if len(story_ids) != len(weights) or len(story_ids) != int(np.diff(ptr).sum()):
        raise ValueError("story_ids/target_tokens do not match ptr")
    if np.any(weights < 0):
        raise ValueError("target_tokens must be non-negative")
    if len(story_ids) and (story_ids.min() < 0 or story_ids.max() >= len(scores)):
        raise ValueError("story_ids out of range for story_scores")
    block_idx = np.repeat(np.arange(n_blocks, dtype=np.int64), np.diff(ptr))
    total_w = np.bincount(block_idx, weights=weights, minlength=n_blocks)
    if np.any(total_w <= 0):
        raise ValueError("every block must have at least one target position")
    weighted = np.bincount(block_idx, weights=weights * scores[story_ids], minlength=n_blocks)
    return weighted / total_w
