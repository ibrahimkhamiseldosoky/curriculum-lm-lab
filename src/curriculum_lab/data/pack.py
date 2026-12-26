"""Stage 1: pack tokenized stories into fixed-length next-token prediction blocks."""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..config import resolve_paths
from .download import sha256_file


def block_id(split: str, index: int) -> str:
    return f"{split}-blk-{index:07d}"


def pack_split(
    split: str,
    tokens_bin: Path,
    offsets_npy: Path,
    block_len: int,
    out_blocks_bin: Optional[Path] = None,
    out_meta_json: Optional[Path] = None,
    out_stories_npz: Optional[Path] = None,
    copy_chunks_blocks: int = 16384,
) -> Dict[str, Any]:
    """Cut a flat token stream into blocks of `block_len` (= context_length + 1).

    Block i gives input tokens block[i, :-1] and targets block[i, 1:].
    Also records which stories overlap each block (for later difficulty aggregation).
    """
    tokens_bin = Path(tokens_bin)
    offsets = np.load(offsets_npy)
    n_stories = len(offsets) - 1
    n_tokens = int(offsets[-1])
    tokens = np.memmap(tokens_bin, dtype=np.uint16, mode="r", shape=(n_tokens,))
    n_blocks = n_tokens // block_len
    used = n_blocks * block_len
    remainder = n_tokens - used

    out_blocks_bin = Path(out_blocks_bin) if out_blocks_bin else tokens_bin.parent / f"{split}_blocks.bin"
    out_meta_json = Path(out_meta_json) if out_meta_json else tokens_bin.parent / f"{split}_blocks_meta.json"
    out_stories_npz = Path(out_stories_npz) if out_stories_npz else tokens_bin.parent / f"{split}_blocks_stories.npz"

    blocks = np.memmap(out_blocks_bin, dtype=np.uint16, mode="w+", shape=(n_blocks, block_len))
    for i in range(0, n_blocks, copy_chunks_blocks):
        j = min(n_blocks, i + copy_chunks_blocks)
        blocks[i:j] = tokens[i * block_len : j * block_len].reshape(-1, block_len)
    blocks.flush()
    del blocks

    # Story -> block mapping (overlap in tokens).
    if n_blocks > 0 and n_stories > 0:
        story_ends = offsets[1:]
        b_start = np.arange(n_blocks, dtype=np.int64) * block_len
        b_end = b_start + block_len
        first = np.searchsorted(story_ends, b_start, side="right")
        last = np.searchsorted(story_ends, b_end - 1, side="right")
        first = np.minimum(first, n_stories - 1)
        last = np.minimum(last, n_stories - 1)
        counts = last - first + 1
        ptr = np.zeros(n_blocks + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        total_pairs = int(ptr[-1])
        rep_first = np.repeat(first, counts)
        rep_ptr = np.repeat(ptr[:-1], counts)
        story_ids = (rep_first + (np.arange(total_pairs, dtype=np.int64) - rep_ptr)).astype(np.int32)
        story_start_tok = offsets[story_ids]
        story_end_tok = offsets[story_ids + 1]
        bs = np.repeat(b_start, counts)
        be = np.repeat(b_end, counts)
        overlap = np.minimum(be, story_end_tok) - np.maximum(bs, story_start_tok)
        np.savez_compressed(
            out_stories_npz,
            ptr=ptr,
            story_ids=story_ids,
            overlap_tokens=overlap.astype(np.uint16),
        )
    else:
        np.savez_compressed(
            out_stories_npz,
            ptr=np.zeros(n_blocks + 1, dtype=np.int64),
            story_ids=np.zeros(0, dtype=np.int32),
            overlap_tokens=np.zeros(0, dtype=np.uint16),
        )

    meta = {
        "split": split,
        "num_blocks": int(n_blocks),
        "block_len": int(block_len),
        "context_length": int(block_len - 1),
        "num_stories": int(n_stories),
        "num_tokens_total": int(n_tokens),
        "num_tokens_used": int(used),
        "remainder_tokens_dropped": int(remainder),
        "first_block_id": block_id(split, 0) if n_blocks else None,
        "last_block_id": block_id(split, n_blocks - 1) if n_blocks else None,
        "blocks_bin": str(out_blocks_bin),
        "blocks_sha256": sha256_file(out_blocks_bin),
        "stories_map": str(out_stories_npz),
        "source_tokens_bin": str(tokens_bin),
        "source_tokens_sha256": sha256_file(tokens_bin),
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    out_meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def pack_dataset(cfg: Dict[str, Any], splits=("train", "validation", "test")) -> Dict[str, Any]:
    """Pack all tokenized splits into context_length+1 blocks and write a manifest."""
    paths = resolve_paths(cfg)
    processed_dir, manifests_dir = paths["processed_dir"], paths["manifests_dir"]
    context_length = int(cfg["data"]["tokenizer"]["context_length"])
    block_len = context_length + 1

    manifest: Dict[str, Any] = {
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "context_length": context_length,
        "block_len": block_len,
        "packing": "stories concatenated in order with per-story EOS; blocks of context_length+1 tokens; next-token targets shifted by one",
        "splits": {},
    }
    for split in splits:
        tokens_bin = processed_dir / f"{split}_tokens.bin"
        offsets_npy = processed_dir / f"{split}_stories.npy"
        if not tokens_bin.exists():
            print(f"[pack] skip {split}: {tokens_bin} not found")
            continue
        meta = pack_split(split, tokens_bin, offsets_npy, block_len)
        manifest["splits"][split] = meta
        print(
            f"[pack] {split}: {meta['num_blocks']} blocks x {block_len} tokens "
            f"({meta['num_tokens_used']:,} tokens used, {meta['remainder_tokens_dropped']} dropped)"
        )
    manifest_path = manifests_dir / "packing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pack] manifest -> {manifest_path}")
    return manifest


class PackedBlocks:
    """Read-only view of packed blocks for one split."""

    def __init__(self, blocks_bin: Path, meta_json: Path):
        self.meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
        self.blocks_path = Path(blocks_bin)
        self.num_blocks = int(self.meta["num_blocks"])
        self.block_len = int(self.meta["block_len"])
        self.context_length = self.block_len - 1
        self.split = self.meta["split"]
        if self.num_blocks > 0:
            self._tokens = np.memmap(self.blocks_path, dtype=np.uint16, mode="r", shape=(self.num_blocks, self.block_len))
        else:
            self._tokens = None

    @classmethod
    def from_processed_dir(cls, processed_dir: Path, split: str) -> "PackedBlocks":
        processed_dir = Path(processed_dir)
        return cls(processed_dir / f"{split}_blocks.bin", processed_dir / f"{split}_blocks_meta.json")

    def ids(self, indices: Sequence[int]) -> np.ndarray:
        """Return blocks [B, block_len] as int64 numpy array."""
        idx = np.asarray(indices, dtype=np.int64)
        return np.array(self._tokens[idx], dtype=np.int64, copy=True)

    def get_batch(self, indices: Sequence[int], device=None) -> "tuple[torch.Tensor, torch.Tensor]":
        arr = self.ids(indices)
        x = torch.from_numpy(np.ascontiguousarray(arr[:, :-1]))
        y = torch.from_numpy(np.ascontiguousarray(arr[:, 1:]))
        if device is not None:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
        return x, y
