"""Stage 1: train one byte-level BPE tokenizer on the training split and tokenize all splits."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np

from ..config import resolve_paths
from .download import sha256_file

TRAINABLE_SPLITS = ("train", "validation", "test")


def texts_from_jsonl(path: Path, batch_size: int = 4096) -> Iterator[str]:
    batch = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            batch.append(json.loads(line)["text"])
            if len(batch) >= batch_size:
                yield from batch
                batch = []
    if batch:
        yield from batch


def count_lines(path: Path) -> int:
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def tokenizer_dir_for(cfg: Dict[str, Any]) -> Path:
    return resolve_paths(cfg)["tokenizer_dir"] / cfg["data"]["tokenizer"]["name"]


def train_tokenizer(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Train the byte-level BPE tokenizer on data/processed/train.jsonl only."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok_cfg = cfg["data"]["tokenizer"]
    paths = resolve_paths(cfg)
    processed_dir, manifests_dir = paths["processed_dir"], paths["manifests_dir"]
    out_dir = tokenizer_dir_for(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    cfg_path = out_dir / "tokenizer_config.json"
    train_jsonl = processed_dir / "train.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(f"Missing {train_jsonl}. Run preprocessing first.")

    if tok_path.exists() and cfg_path.exists() and not force:
        tok_cfg_saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        tok_cfg_saved["reused"] = True
        print(f"[tokenize] reusing tokenizer at {tok_path}")
        return tok_cfg_saved

    eos_token = tok_cfg["eos_token"]
    vocab_size = int(tok_cfg["vocab_size"])
    n_stories = count_lines(train_jsonl)
    train_sha = sha256_file(train_jsonl)

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=int(tok_cfg.get("min_frequency", 2)),
        special_tokens=[eos_token],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    print(f"[tokenize] training byte-level BPE, vocab {vocab_size}, on {n_stories} training stories ...")
    tok.train_from_iterator(texts_from_jsonl(train_jsonl), trainer=trainer, length=n_stories)
    actual_vocab = tok.get_vocab_size()
    if actual_vocab != vocab_size:
        raise RuntimeError(f"Tokenizer vocab size {actual_vocab} != requested {vocab_size}")
    tok.save(str(tok_path))

    config = {
        "name": tok_cfg["name"],
        "type": "byte_level_bpe",
        "vocab_size": actual_vocab,
        "eos_token": eos_token,
        "eos_id": tok.token_to_id(eos_token),
        "trained_on_split": "train",
        "trained_on_file": "data/processed/train.jsonl",
        "trained_on_sha256": train_sha,
        "training_stories": n_stories,
        "min_frequency": int(tok_cfg.get("min_frequency", 2)),
        "context_length": int(tok_cfg["context_length"]),
        "tokenizer_sha256": sha256_file(tok_path),
        "trained_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    manifest_path = manifests_dir / "tokenizer_manifest.json"
    manifest_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[tokenize] saved tokenizer -> {tok_path} (eos_id={config['eos_id']})")
    return config


def load_tokenizer(cfg: Dict[str, Any]):
    from tokenizers import Tokenizer

    tok_path = tokenizer_dir_for(cfg) / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer {tok_path}. Train the tokenizer first.")
    return Tokenizer.from_file(str(tok_path))


def load_tokenizer_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg_path = tokenizer_dir_for(cfg) / "tokenizer_config.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def encode_story(text: str, tok, eos_id: int) -> list:
    """Tokenize one story independently and append the end-of-story token."""
    return list(tok.encode(text, add_special_tokens=False).ids) + [eos_id]


def tokenize_split(
    jsonl_path: Path,
    tokens_bin: Path,
    offsets_npy: Path,
    tok,
    eos_id: int,
    batch_size: int = 2048,
) -> Dict[str, Any]:
    """Encode every story independently (+EOS) into a flat uint16 token stream.

    offsets_npy stores cumulative token offsets (len = n_stories + 1), so story i
    occupies tokens[offsets[i]:offsets[i+1]] of tokens_bin.
    """
    offsets = [0]
    lengths = []
    texts = []
    n_written = 0
    cumulative = 0
    with open(tokens_bin, "wb") as out:
        def flush():
            nonlocal cumulative, n_written
            if not texts:
                return
            encs = tok.encode_batch(texts, add_special_tokens=False)
            arrays = []
            for enc in encs:
                ids = enc.ids
                arrays.append(np.asarray(ids + [eos_id], dtype=np.uint16))
                lengths.append(len(ids) + 1)
                cumulative += len(ids) + 1
                offsets.append(cumulative)
            out.write(np.concatenate(arrays).tobytes())
            n_written += len(texts)
            texts.clear()

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                texts.append(json.loads(line)["text"])
                if len(texts) >= batch_size:
                    flush()
                if (i + 1) % 500000 == 0:
                    print(f"[tokenize] {jsonl_path.name}: {i + 1} stories, {cumulative:,} tokens")
        flush()

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    np.save(offsets_npy, offsets_arr)
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    stats = {
        "stories": int(n_written),
        "tokens": int(cumulative),
        "mean_tokens_per_story": float(lengths_arr.mean()) if n_written else 0.0,
        "max_tokens_per_story": int(lengths_arr.max()) if n_written else 0,
        "min_tokens_per_story": int(lengths_arr.min()) if n_written else 0,
        "tokens_bin_bytes": tokens_bin.stat().st_size,
        "tokens_bin_sha256": sha256_file(tokens_bin),
        "tokens_bin": str(tokens_bin),
        "offsets_npy": str(offsets_npy),
    }
    return stats


def tokenize_dataset(cfg: Dict[str, Any], splits=TRAINABLE_SPLITS) -> Dict[str, Any]:
    """Tokenize the requested splits with the saved tokenizer and write a manifest."""
    paths = resolve_paths(cfg)
    processed_dir, manifests_dir = paths["processed_dir"], paths["manifests_dir"]
    tok_cfg = load_tokenizer_config(cfg)
    tok = load_tokenizer(cfg)
    eos_id = int(tok_cfg["eos_id"])

    manifest: Dict[str, Any] = {
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "tokenizer": {
            "name": tok_cfg["name"],
            "vocab_size": tok_cfg["vocab_size"],
            "eos_token": tok_cfg["eos_token"],
            "eos_id": eos_id,
            "tokenizer_sha256": tok_cfg["tokenizer_sha256"],
        },
        "per_story_eos": True,
        "dtype": "uint16",
        "splits": {},
    }
    for split in splits:
        jsonl_path = processed_dir / f"{split}.jsonl"
        if not jsonl_path.exists():
            print(f"[tokenize] skip {split}: {jsonl_path} not found")
            continue
        if count_lines(jsonl_path) == 0:
            print(f"[tokenize] skip {split}: no stories")
            continue
        tokens_bin = processed_dir / f"{split}_tokens.bin"
        offsets_npy = processed_dir / f"{split}_stories.npy"
        print(f"[tokenize] encoding {split} ...")
        stats = tokenize_split(jsonl_path, tokens_bin, offsets_npy, tok, eos_id)
        manifest["splits"][split] = stats
        print(
            f"[tokenize] {split}: {stats['stories']} stories, {stats['tokens']:,} tokens "
            f"(mean {stats['mean_tokens_per_story']:.1f}/story)"
        )
    manifest_path = manifests_dir / "tokenization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[tokenize] manifest -> {manifest_path}")
    return manifest
