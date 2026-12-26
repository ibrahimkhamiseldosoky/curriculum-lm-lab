"""Independently validate a completed training run directory."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.evaluation.run_audit import RunValidationError, validate_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a completed run")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    try:
        report = validate_run(run_dir)
    except RunValidationError as exc:
        print(json.dumps({"valid": False, "run_dir": str(run_dir), "error": str(exc)}, indent=2))
        raise SystemExit(1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
