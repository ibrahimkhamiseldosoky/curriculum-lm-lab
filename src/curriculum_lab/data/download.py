"""Stage 1: download the raw TinyStories text files and record provenance."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import resolve_paths


def sha256_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_dataset_metadata(repo_id: str, revision: Optional[str] = None) -> Dict[str, Any]:
    """Read revision, license and file list from the Hugging Face API."""
    from huggingface_hub import HfApi

    # token=False: the dataset is public; ignore any stored (possibly expired) token.
    info = HfApi(token=False).dataset_info(repo_id, revision=revision)
    card = getattr(info, "card_data", None)
    license_name = None
    if card is not None:
        try:
            license_name = card.get("license")
        except AttributeError:
            license_name = getattr(card, "license", None)
    if not license_name:
        for tag in info.tags or []:
            if tag.startswith("license:"):
                license_name = tag.split(":", 1)[1]
    files = {}
    for sibling in info.siblings or []:
        files[sibling.rfilename] = getattr(sibling, "size", None)
    return {
        "repo_id": repo_id,
        "resolved_revision": info.sha,
        "license": license_name,
        "last_modified": str(info.last_modified) if info.last_modified else None,
        "files": files,
    }


def download_dataset(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Download train/validation text files into data/raw and write a manifest."""
    from huggingface_hub import hf_hub_download

    ds = cfg["data"]["dataset"]
    paths = resolve_paths(cfg)
    raw_dir = paths["raw_dir"]
    manifests_dir = paths["manifests_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    revision = ds["revision"]
    repo_id = ds["repo_id"]

    meta = fetch_dataset_metadata(repo_id, revision)
    if meta["resolved_revision"] and meta["resolved_revision"] != revision:
        raise RuntimeError(
            f"Revision mismatch: config pins {revision}, hub returned {meta['resolved_revision']}"
        )
    license_name = meta["license"] or ds.get("license")
    if ds.get("license") and license_name and license_name != ds["license"]:
        raise RuntimeError(f"License mismatch: config {ds['license']} vs hub {license_name}")

    manifest: Dict[str, Any] = {
        "repo_id": repo_id,
        "revision_requested": revision,
        "revision_resolved": meta["resolved_revision"],
        "license": license_name,
        "last_modified": meta["last_modified"],
        "downloaded_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "files": [],
    }

    for split_name, key in (("train_source", "train_file"), ("validation_source", "valid_file")):
        filename = ds[key]
        dest = raw_dir / filename
        if force or not dest.exists():
            print(f"[download] fetching {filename} @ {revision[:12]} ...")
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
                local_dir=str(raw_dir),
                token=False,
            )
            if Path(path).resolve() != dest.resolve():
                # Keep the canonical file name in data/raw.
                dest.write_bytes(Path(path).read_bytes())
        entry = {
            "split": split_name,
            "filename": filename,
            "path": str(dest.relative_to(raw_dir.parent.parent)).replace("\\", "/"),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
        manifest["files"].append(entry)
        print(f"[download] {filename}: {entry['bytes'] / 1e9:.3f} GB, sha256 {entry['sha256'][:16]}...")

    manifest_path = manifests_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[download] manifest -> {manifest_path}")
    return manifest
