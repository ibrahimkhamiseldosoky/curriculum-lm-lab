"""Stage 1: parse raw stories, remove empties and duplicates, assign stable IDs, split."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from ..config import resolve_paths
from .download import sha256_file


def iter_stories(path: Path, delimiter: str, chunk_chars: int = 32 * 1024 * 1024) -> Iterator[str]:
    """Stream raw stories separated by `delimiter` without loading the whole file."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        buf = ""
        while True:
            chunk = f.read(chunk_chars)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(delimiter)
            buf = parts.pop()
            for part in parts:
                yield part
        if buf:
            yield buf


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def make_story_id(split_tag: str, h: str) -> str:
    return f"ts-{split_tag}-{h[:16]}"


def _hash_to_unit(h: str, salt: str) -> float:
    digest = hashlib.sha1((salt + ":" + h).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def preprocess_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build data/processed/{train,validation,test}.jsonl and a manifest."""
    ds = cfg["data"]["dataset"]
    split_cfg = cfg["data"]["split"]
    paths = resolve_paths(cfg)
    raw_dir, processed_dir, manifests_dir = paths["raw_dir"], paths["processed_dir"], paths["manifests_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    delimiter = ds["delimiter"]
    test_fraction = float(split_cfg["test_fraction"])
    salt = str(split_cfg["seed"])

    out_paths = {
        "train": processed_dir / "train.jsonl",
        "validation": processed_dir / "validation.jsonl",
        "test": processed_dir / "test.jsonl",
    }
    files = {k: open(p, "w", encoding="utf-8", newline="\n") for k, p in out_paths.items()}
    stats: Dict[str, Dict[str, Any]] = {
        k: {
            "records": 0,
            "chars": 0,
            "empty_removed": 0,
            "duplicates_removed_within_source": 0,
            "duplicates_removed_cross_source": 0,
        }
        for k in out_paths
    }
    duplicate_examples: List[Dict[str, Any]] = []
    seen: Dict[str, Dict[str, str]] = {}  # text hash -> {"id":..., "split":...}
    MAX_DUP_EXAMPLES = 25

    def handle(raw: str, source_split: str, source_index: int, can_route_to_test: bool) -> None:
        text = raw.strip()
        if not text:
            stats["train" if source_split == "train_source" else "validation"]["empty_removed"] += 1
            return
        h = text_hash(text)
        record_split = "train" if source_split == "train_source" else "validation"
        existing = seen.get(h)
        if existing is not None:
            cross = existing["split"] != ("test" if record_split == "train" else record_split)
            stat_key = "duplicates_removed_within_source" if not cross else "duplicates_removed_cross_source"
            # Duplicates inside train stay "within source" even if the kept copy was routed to test.
            if source_split == "train_source" and existing["split"] in ("train", "test"):
                stat_key = "duplicates_removed_within_source"
            stats[record_split][stat_key] += 1
            if len(duplicate_examples) < MAX_DUP_EXAMPLES:
                duplicate_examples.append(
                    {
                        "source": source_split,
                        "source_index": source_index,
                        "kept_id": existing["id"],
                        "kept_split": existing["split"],
                        "kind": stat_key,
                        "preview": text[:120],
                    }
                )
            return
        if can_route_to_test and _hash_to_unit(h, salt) < test_fraction:
            split, tag = "test", "test"
        elif record_split == "train":
            split, tag = "train", "train"
        else:
            split, tag = "validation", "valid"
        story_id = make_story_id(tag, h)
        seen[h] = {"id": story_id, "split": split}
        rec = {"id": story_id, "text": text, "split": split, "source_index": source_index}
        files[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[split]["records"] += 1
        stats[split]["chars"] += len(text)

    sources: List[Tuple[str, Path, bool]] = [
        ("train_source", raw_dir / ds["train_file"], True),
        ("validation_source", raw_dir / ds["valid_file"], False),
    ]
    for source_split, raw_path, can_route in sources:
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw file {raw_path}. Run the download step first.")
        n_source = 0
        for idx, raw in enumerate(iter_stories(raw_path, delimiter)):
            n_source += 1
            handle(raw, source_split, idx, can_route)
            if n_source % 500000 == 0:
                print(f"[preprocess] {source_split}: scanned {n_source} stories ...")
        stats["train" if source_split == "train_source" else "validation"]["source_records"] = n_source
        print(f"[preprocess] {source_split}: scanned {n_source} stories total")

    for f in files.values():
        f.close()

    manifest: Dict[str, Any] = {
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "dataset": {
            "repo_id": ds["repo_id"],
            "revision": ds["revision"],
            "license": ds["license"],
        },
        "text_transform": "strip leading/trailing whitespace around the story delimiter; text otherwise unchanged",
        "deduplication": "exact text duplicates (sha1 of stripped UTF-8 text); first occurrence kept",
        "id_scheme": "ts-<train|valid|test>-<first 16 hex chars of sha1(text)>",
        "split_policy": {
            "validation": "official TinyStories validation file (minus duplicates of train)",
            "test": f"deterministic hash carve-out of {test_fraction:.4f} of train-source stories (seed {salt}); never used for training or difficulty calibration",
        },
        "splits": {},
        "duplicate_examples": duplicate_examples,
    }
    for split, p in out_paths.items():
        s = stats[split]
        manifest["splits"][split] = {
            **s,
            "final_records": s["records"],
            "jsonl": str(p.relative_to(p.parents[2])).replace("\\", "/"),
            "jsonl_sha256": sha256_file(p),
            "jsonl_bytes": p.stat().st_size,
        }
        print(
            f"[preprocess] {split}: {s['records']} stories, {s['chars'] / 1e6:.1f}M chars, "
            f"empty removed {s['empty_removed']}, duplicates removed "
            f"{s['duplicates_removed_within_source']} (within) + {s['duplicates_removed_cross_source']} (cross)"
        )

    manifest_path = manifests_dir / "preprocessing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[preprocess] manifest -> {manifest_path}")
    return manifest
