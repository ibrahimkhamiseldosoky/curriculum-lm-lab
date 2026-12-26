"""Stage 1 data validation tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from curriculum_lab.data.download import sha256_file
from curriculum_lab.data.pack import PackedBlocks, pack_split
from curriculum_lab.data.preprocess import iter_stories, preprocess_dataset, text_hash
from curriculum_lab.data.tokenize import (
    encode_story,
    load_tokenizer,
    load_tokenizer_config,
    tokenize_dataset,
    train_tokenizer,
)

DELIM = "<|endoftext|>"


def _write_raw(path: Path, stories, delimiter=DELIM) -> None:
    path.write_text(delimiter.join(stories), encoding="utf-8")


def _tiny_cfg(tmp_path: Path, vocab_size: int = 300, test_fraction: float = 0.0):
    return {
        "data": {
            "dataset": {
                "repo_id": "roneneldan/TinyStories",
                "revision": "test",
                "license": "cdla-sharing-1.0",
                "train_file": "train_raw.txt",
                "valid_file": "valid_raw.txt",
                "delimiter": DELIM,
            },
            "split": {"test_fraction": test_fraction, "seed": 1234},
            "tokenizer": {
                "name": "tiny_tok",
                "vocab_size": vocab_size,
                "eos_token": "<|eos|>",
                "min_frequency": 2,
                "context_length": 16,
            },
            "paths": {
                "raw_dir": str(tmp_path / "raw"),
                "processed_dir": str(tmp_path / "processed"),
                "manifests_dir": str(tmp_path / "manifests"),
                "tokenizer_dir": str(tmp_path / "artifacts" / "tokenizers"),
            },
        }
    }


def _synthetic_stories(n: int, prefix: str = "Story"):
    return [
        f"One day a little {['dog', 'cat', 'bird'][i % 3]} named {prefix}{i} went to the park and played with a red ball. "
        f"It was happy and said hello to the big tree and the small sun. The end number {i}."
        for i in range(n)
    ]


def test_iter_stories_splits_on_delimiter(tmp_path):
    p = tmp_path / "raw.txt"
    _write_raw(p, [" first story ", " second story", "third story "])
    stories = [s.strip() for s in iter_stories(p, DELIM)]
    assert [s for s in stories if s] == ["first story", "second story", "third story"]


def test_preprocess_removes_empty_and_duplicates(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    train = ["A nice story about a dog.", "   ", "A nice story about a dog.", "Another story about a cat.",
             "A third story about a bird."]
    valid = ["A validation story.", "A validation story.", "A nice story about a dog.", "Second validation story."]
    _write_raw(raw / "train_raw.txt", train)
    _write_raw(raw / "valid_raw.txt", valid)
    cfg = _tiny_cfg(tmp_path)

    manifest = preprocess_dataset(cfg)
    s = manifest["splits"]
    # train: 3 empty-free unique stories, 1 empty, 1 duplicate
    assert s["train"]["source_records"] == 5
    assert s["train"]["empty_removed"] == 1
    assert s["train"]["duplicates_removed_within_source"] == 1
    assert s["train"]["final_records"] == 3
    # valid: 2 unique stories; 1 within-valid duplicate, 1 cross-split duplicate of a train story
    assert s["validation"]["final_records"] == 2
    assert s["validation"]["duplicates_removed_within_source"] == 1
    assert s["validation"]["duplicates_removed_cross_source"] == 1
    assert s["test"]["final_records"] == 0

    train_rows = [json.loads(l) for l in (tmp_path / "processed" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    valid_rows = [json.loads(l) for l in (tmp_path / "processed" / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    train_ids = {r["id"] for r in train_rows}
    valid_ids = {r["id"] for r in valid_rows}
    assert len(train_ids) == 3 and len(valid_ids) == 2
    assert train_ids.isdisjoint(valid_ids)
    # texts preserved, no overlap between splits
    assert {r["text"] for r in train_rows}.isdisjoint({r["text"] for r in valid_rows})
    # stable IDs from text hash
    for r in train_rows:
        assert r["id"] == f"ts-train-{text_hash(r['text'])[:16]}"
    assert manifest["dataset"]["license"] == "cdla-sharing-1.0"
    assert manifest["dataset"]["revision"] == "test"
    # manifest written
    assert (tmp_path / "manifests" / "preprocessing_manifest.json").exists()


def test_preprocess_is_deterministic_and_carves_test_split(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_raw(raw / "train_raw.txt", _synthetic_stories(60))
    _write_raw(raw / "valid_raw.txt", _synthetic_stories(5, prefix="Valid"))
    cfg = _tiny_cfg(tmp_path, test_fraction=0.25)
    m1 = preprocess_dataset(cfg)
    paths = tmp_path / "processed"
    first = {k: sha256_file(paths / f"{k}.jsonl") for k in ("train", "validation", "test")}
    assert m1["splits"]["test"]["final_records"] > 0
    assert m1["splits"]["train"]["final_records"] + m1["splits"]["test"]["final_records"] == 60
    rows = {k: [json.loads(l) for l in (paths / f"{k}.jsonl").read_text(encoding="utf-8").splitlines()]
            for k in ("train", "test", "validation")}
    # test stories come only from the train source; all three splits disjoint
    assert {r["source_index"] for r in rows["validation"]} == set(range(5))
    ids = [set(r["id"] for r in rows[k]) for k in ("train", "test", "validation")]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    # rerun is byte-identical (stable IDs, stable split)
    preprocess_dataset(cfg)
    second = {k: sha256_file(paths / f"{k}.jsonl") for k in ("train", "validation", "test")}
    assert first == second


def test_tokenizer_train_tokenize_and_pack(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_raw(raw / "train_raw.txt", _synthetic_stories(80))
    _write_raw(raw / "valid_raw.txt", _synthetic_stories(10, prefix="Valid"))
    cfg = _tiny_cfg(tmp_path, vocab_size=300)
    preprocess_dataset(cfg)

    tok_cfg = train_tokenizer(cfg)
    assert tok_cfg["vocab_size"] == 300
    assert tok_cfg["eos_id"] == load_tokenizer(cfg).token_to_id("<|eos|>")
    assert tok_cfg["trained_on_split"] == "train"
    assert tok_cfg["trained_on_sha256"] == sha256_file(tmp_path / "processed" / "train.jsonl")

    tok = load_tokenizer(cfg)
    assert tok.get_vocab_size() == 300
    # roundtrip preserves text exactly; EOS is appended per story independently
    text = "Once upon a time, a tiny dog ran to the park! It said: 'Hello!' 123"
    ids = encode_story(text, tok, tok_cfg["eos_id"])
    assert ids[-1] == tok_cfg["eos_id"]
    assert ids.count(tok_cfg["eos_id"]) == 1
    assert tok.decode(ids[:-1], skip_special_tokens=False) == text
    assert tok.encode(text, add_special_tokens=False).ids == ids[:-1]

    manifest = tokenize_dataset(cfg)
    splits = manifest["splits"]
    assert set(splits) == {"train", "validation"}
    offsets = np.load(tmp_path / "processed" / "train_stories.npy")
    n_stories = splits["train"]["stories"]
    assert len(offsets) == n_stories + 1
    assert offsets[0] == 0 and int(offsets[-1]) == splits["train"]["tokens"]
    tokens = np.memmap(tmp_path / "processed" / "train_tokens.bin", dtype=np.uint16, mode="r")
    assert len(tokens) == splits["train"]["tokens"]
    # every story ends with EOS
    eos = tok_cfg["eos_id"]
    for i in range(n_stories):
        assert int(tokens[offsets[i + 1] - 1]) == eos
        assert int(tokens[offsets[i]]) != eos
    assert int((tokens == eos).sum()) == n_stories

    # pack into blocks of context_length + 1 = 17
    blocks_bin = tmp_path / "processed" / "train_blocks.bin"
    meta_json = tmp_path / "processed" / "train_blocks_meta.json"
    stories_npz = tmp_path / "processed" / "train_blocks_stories.npz"
    meta = pack_split("train", tmp_path / "processed" / "train_tokens.bin",
                      tmp_path / "processed" / "train_stories.npy", block_len=17,
                      out_blocks_bin=blocks_bin, out_meta_json=meta_json, out_stories_npz=stories_npz)
    total_tokens = splits["train"]["tokens"]
    assert meta["num_blocks"] == total_tokens // 17
    assert meta["num_tokens_used"] + meta["remainder_tokens_dropped"] == total_tokens
    pb = PackedBlocks(blocks_bin, meta_json)
    assert pb.num_blocks == meta["num_blocks"] and pb.context_length == 16
    # blocks are the token stream cut in order
    flat = np.asarray(tokens[: meta["num_blocks"] * 17])
    assert np.array_equal(np.asarray(pb._tokens).reshape(-1), flat)
    x, y = pb.get_batch([0, 1])
    assert x.shape == (2, 16) and y.shape == (2, 16)
    assert np.array_equal(x[0].numpy(), flat[:16]) and np.array_equal(y[0].numpy(), flat[1:17])
    # block -> story mapping covers all blocks and overlaps sum to block tokens per block
    data = np.load(stories_npz)
    ptr, sids, overlap = data["ptr"], data["story_ids"], data["overlap_tokens"]
    assert len(ptr) == meta["num_blocks"] + 1
    assert np.all(np.add.reduceat(overlap.astype(np.int64), ptr[:-1]) == 17)
    assert sids.min() >= 0 and sids.max() < n_stories
    assert meta["first_block_id"] == "train-blk-0000000"
    assert (tmp_path / "processed" / "test_tokens.bin").exists() is False


def test_load_tokenizer_config_returns_saved_metadata(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_raw(raw / "train_raw.txt", _synthetic_stories(40))
    _write_raw(raw / "valid_raw.txt", _synthetic_stories(4, prefix="Valid"))
    cfg = _tiny_cfg(tmp_path, vocab_size=300)
    preprocess_dataset(cfg)
    train_tokenizer(cfg)
    saved = load_tokenizer_config(cfg)
    assert saved["vocab_size"] == 300 and saved["name"] == "tiny_tok"
