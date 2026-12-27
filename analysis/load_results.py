"""Loading and writing helpers for the curriculum-lm-lab main analysis.

This module is deliberately independent of the training package: it consumes
the frozen artifacts written by the training runs (JSON / JSONL / YAML). The
analysis package can therefore be imported and tested without touching a GPU.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

_PACKAGE_PARENT = Path(__file__).resolve().parents[1]
REPO_ROOT = (
    _PACKAGE_PARENT
    if (_PACKAGE_PARENT / "src" / "curriculum_lab").is_dir()
    else Path.cwd()
)

ARMS: Sequence[str] = ("A", "B", "C", "D")
SEEDS: Sequence[int] = (101, 202, 303)
BUCKET_NAMES: Sequence[str] = tuple(f"bucket_{i:02d}" for i in range(10))

# Frozen protocol v1.0 / main matrix constants.
PROTOCOL_VERSION = "1.0"
PROTOCOL_PATH = "docs/experiment_protocol.md"
ADDENDUM_PATH = "docs/experiment_protocol_addendum.md"
PILOT_REPORT_PATH = "docs/pilot_report.md"

EXPECTED_COMMIT = "5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe"
EXPECTED_STEPS = 1525
EXPECTED_TOKENS = 24_985_600
EXPECTED_PLANNED_TOKENS = 24_985_600
EXPECTED_BUDGET_TOKENS = 25_000_000
EXPECTED_TOKENS_PER_STEP = 16_384
EXPECTED_DRAWS_PER_STEP = 32
EXPECTED_DRAWS = 48_800
EXPECTED_PARAM_COUNT = 10_104_960
EXPECTED_PERIODIC_EVALS = 24
EXPECTED_PERIODIC_STEPS: Sequence[int] = tuple(62 + 61 * i for i in range(24))
EXPECTED_PERIODIC_BLOCKS = 1024
EXPECTED_PERIODIC_TOKENS_EVALUATED = 1024 * 512
EXPECTED_FINAL_VAL_BLOCKS = 10_558
EXPECTED_FINAL_VAL_TOKENS_EVALUATED = 5_405_696
EXPECTED_TEST_BLOCKS = 10_477
EXPECTED_TEST_TOKENS_EVALUATED = 5_364_224
EXPECTED_FINAL_VAL_SPLIT = "validation"
EXPECTED_FINAL_TEST_SPLIT = "test"
EXPECTED_CHECKPOINT_INTERVAL_TOKENS = 5_000_000
EXPECTED_PERIODIC_CHECKPOINT_STEPS: Mapping[int, int] = {
    5_000_000: 306,
    10_000_000: 611,
    15_000_000: 916,
    20_000_000: 1221,
}
# keep_last: 3 means step_0000306 is pruned once step_0001221 exists.  The
# final checkpoint plus the three newest periodic checkpoints remain.
EXPECTED_PERSISTED_PERIODIC_CHECKPOINT_STEPS: Sequence[int] = (611, 916, 1221)
EXPECTED_GENERATION_PROMPTS: Sequence[str] = ("Once upon a time", "The little dog")

EXPECTED_PROBE_SEED = 9001
EXPECTED_PROBE_BLOCKS_PER_BUCKET = 128
EXPECTED_PROBE_NUM_BLOCKS = 1280
EXPECTED_CANDIDATE_BUCKETS_SHA1 = "6a427de930b47f581a26f9e87ae4dc1578ce1625"
EXPECTED_PROBE_SETS_SHA1 = "efcbc310b85b8be9ae4f6e8aab548443539c2a8b"
EXPECTED_TRAIN_BLOCKS = 1_035_050
EXPECTED_ELIGIBLE_BLOCKS = 1_033_770
EXPECTED_PER_BUCKET_BLOCKS = 103_505
EXPECTED_PER_BUCKET_ELIGIBLE = 103_377
EXPECTED_VAL_BLOCKS = 10_558
EXPECTED_TEST_BLOCKS_PACKED = 10_477

EXPECTED_DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
EXPECTED_TOKENIZER_SHA256 = "19cd7037df5af1bc487dc976394485d02e5fd0cc52be484481ca9b698c780d53"
EXPECTED_PACKED_BLOCKS_SHA256 = {
    "train": "844f6aaf766c0ee1e2727b77469e3ce9869d7254bdb172070097e9c95abdcfc8",
    "validation": "9ce905d7a772801e695f9aa980f07a1172543467f61daf72d124788329cb9239",
    "test": "49f06c4722f7912749e8bec55028fe7bd45c1276d7f27a33d28b6f8e180583b4",
}
EXPECTED_DIFFICULTY_FILE_SHA256 = {
    "meta_file_sha256": "0ba2ba34791b0ef8f0e0f6af6c9451fc4c12f501bf7dd67d719c47833e3b923e",
    "buckets_file_sha256": "8094ee2ed8d4dc377b6c3ba26751832a7255a92d14f4132042c51da5ec75f8f8",
    "probes_file_sha256": "b2d939082c714a1272ae636c9c30b9b2f6eaa86f784ca1c479e1673f293ecbac",
}
EXPECTED_ENVIRONMENT = {
    "python_prefix": "3.9.13",
    "torch": "2.6.0+cu124",
    "cuda_version": "12.4",
    "numpy": "2.0.2",
    "gpu_name": "NVIDIA GeForce RTX 2070 SUPER",
    "gpu_total_memory_mb": 8191.5625,
}

EXPECTED_SAMPLER_CONFIG = {
    "A": {"type": "random"},
    "B": {
        "type": "easy_to_hard",
        "kappa": 2.0,
        "probability_floor": 0.02,
        "probability_cap": 0.25,
        "schedule": "linear",
    },
    "C": {
        "type": "hard_to_easy",
        "kappa": 2.0,
        "probability_floor": 0.02,
        "probability_cap": 0.25,
        "schedule": "linear",
    },
    "D": {
        "type": "adaptive",
        "progress_smoothing_beta": 0.5,
        "uniform_mix_alpha": 0.2,
        "probability_floor": 0.02,
        "probability_cap": 0.25,
    },
}

REQUIRED_RUN_FILES = (
    "summary.json",
    "run_metadata.json",
    "run_config.yaml",
    "environment.json",
    "model_info.json",
    "evals.jsonl",
    "metrics.jsonl",
    "sampler_stats.jsonl",
    "generations.jsonl",
    "sampled_ids.jsonl",
    "train.log",
    "checkpoints/final.pt",
)


class AnalysisDataError(RuntimeError):
    """Raised when an input artifact required for analysis is missing or malformed."""


def run_name_for(arm: str, seed: int, prefix: str = "main", suffix: str = "25M") -> str:
    return f"{prefix}_{arm}_seed{seed}_{suffix}"


def expected_run_names() -> List[str]:
    return [run_name_for(arm, seed) for seed in SEEDS for arm in ARMS]


def load_json(path: Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise AnalysisDataError(f"missing JSON file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisDataError(f"cannot read JSON {path}: {exc}") from exc


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise AnalysisDataError(f"missing JSONL file: {path}")
    rows: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AnalysisDataError(f"invalid JSON at {path}:{lineno}: {exc}") from exc
                if not isinstance(rec, dict):
                    raise AnalysisDataError(f"JSONL record is not an object at {path}:{lineno}")
                rows.append(rec)
    except OSError as exc:
        raise AnalysisDataError(f"cannot read JSONL {path}: {exc}") from exc
    return rows


def load_yaml_file(path: Path) -> Any:
    import yaml

    path = Path(path)
    if not path.is_file():
        raise AnalysisDataError(f"missing YAML file: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise AnalysisDataError(f"cannot read YAML {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(dict(row), sort_keys=False) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fieldnames})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def load_matrix_report(path: Path) -> Dict[str, Any]:
    report = load_json(Path(path))
    for key in ("results", "summary", "args"):
        if key not in report:
            raise AnalysisDataError(f"matrix report {path} is missing key {key!r}")
    return report


def load_run_files(run_dir: Path) -> Dict[str, Any]:
    """Read every artifact needed by the analysis from one run directory."""
    run_dir = Path(run_dir)
    missing = [name for name in REQUIRED_RUN_FILES if not (run_dir / name).is_file()]
    if missing:
        raise AnalysisDataError(f"{run_dir.name}: missing required file(s): {missing}")
    return {
        "run_dir": run_dir,
        "summary": load_json(run_dir / "summary.json"),
        "metadata": load_json(run_dir / "run_metadata.json"),
        "config": load_yaml_file(run_dir / "run_config.yaml"),
        "environment": load_json(run_dir / "environment.json"),
        "model_info": load_json(run_dir / "model_info.json"),
        "evals": load_jsonl(run_dir / "evals.jsonl"),
        "metrics": load_jsonl(run_dir / "metrics.jsonl"),
        "sampler_stats": load_jsonl(run_dir / "sampler_stats.jsonl"),
        "generations": load_jsonl(run_dir / "generations.jsonl"),
    }


def list_main_run_directories(results_dir: Path) -> List[Path]:
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise AnalysisDataError(f"results directory does not exist: {results_dir}")
    return sorted(
        p for p in results_dir.iterdir()
        if p.is_dir() and p.name.startswith("main_")
    )
