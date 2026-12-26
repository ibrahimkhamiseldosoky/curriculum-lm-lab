"""Stage 1 data validation tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from curriculum_lab.data.difficulty import (
    block_difficulty_from_story_scores,
    target_story_weights_from_arrays,
)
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


def test_block_difficulty_uses_target_token_weighted_story_scores():
    # block_len = 9 (8 targets per block), 3 blocks, 3 stories:
    # story 0 = [0, 5), story 1 = [5, 17), story 2 = [17, 27)
    # block 0 = [0, 9): story 0 covers positions 0..4, story 1 covers 5..8
    #   targets 1..8 -> weights (4, 4)
    # block 1 = [9, 18): story 1 covers positions 0..7, story 2 covers 8
    #   targets 1..8 -> weights (7, 1)
    # block 2 = [18, 27): story 2 covers all positions -> weight (8,)
    block_len = 9
    offsets = np.array([0, 5, 17, 27], dtype=np.int64)
    ptr = np.array([0, 2, 4, 5], dtype=np.int64)
    story_ids = np.array([0, 1, 1, 2, 2], dtype=np.int32)
    overlap = np.array([5, 4, 8, 1, 9], dtype=np.uint16)

    w = target_story_weights_from_arrays(3, block_len, ptr, story_ids, overlap, offsets)
    assert w["ptr"].tolist() == [0, 2, 4, 5]
    assert w["story_ids"].tolist() == [0, 1, 1, 2, 2]
    assert w["target_tokens"].tolist() == [4, 4, 7, 1, 8]
    per_block = np.add.reduceat(w["target_tokens"], w["ptr"][:-1])
    assert per_block.tolist() == [8, 8, 8]  # context_length targets per block

    scores = np.array([1.0, 2.0, 4.0])
    block_scores = block_difficulty_from_story_scores(
        scores, w["ptr"], w["story_ids"], w["target_tokens"], num_blocks=3
    )
    assert np.allclose(block_scores, [ (4 * 1.0 + 4 * 2.0) / 8, (7 * 2.0 + 1 * 4.0) / 8, 4.0 ])

    # zero-weight pairs are dropped: a story can overlap only the input token
    # (block position 0) and then contributes nothing to targets.
    # block_len 9, 2 blocks = 18 tokens; stories [0,1), [1,17), [17,18).
    # block 0: story 0 at position 0 (weight 0), story 1 at positions 1..8 (weight 8)
    # block 1: story 1 at positions 0..7 (weight 7), story 2 at position 8 (weight 1)
    offsets2 = np.array([0, 1, 17, 18], dtype=np.int64)
    ptr2 = np.array([0, 2, 4], dtype=np.int64)
    sids2 = np.array([0, 1, 1, 2], dtype=np.int32)
    overlap2 = np.array([1, 8, 8, 1], dtype=np.uint16)
    w2 = target_story_weights_from_arrays(2, 9, ptr2, sids2, overlap2, offsets2)
    assert w2["ptr"].tolist() == [0, 1, 3]
    assert w2["story_ids"].tolist() == [1, 1, 2]
    assert w2["target_tokens"].tolist() == [8, 7, 1]
    s2 = block_difficulty_from_story_scores(
        np.array([99.0, 3.0, 5.0]), w2["ptr"], w2["story_ids"], w2["target_tokens"]
    )
    assert np.allclose(s2, [3.0, (7 * 3.0 + 1 * 5.0) / 8])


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
