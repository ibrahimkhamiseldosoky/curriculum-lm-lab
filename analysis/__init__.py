"""Reproducible analysis pipeline for the curriculum-lm-lab main experiment.

The package consumes independently validated run directories and produces:
- one machine-readable dataset of validated per-run results;
- paired statistics and pre-registered hypothesis decisions;
- exposure/adaptive-sampler audits;
- publication-ready figures and captions;
- the automated main experiment report.
"""
from __future__ import annotations

import importlib

__version__ = "1.0.0"

__all__ = [
    "load_results",
    "validate_results",
    "statistics",
    "metrics",
    "comparisons",
    "exposure_analysis",
    "adaptive_analysis",
    "plots",
    "report",
]


def __getattr__(name: str):
    """Lazily import public submodules (avoids importing matplotlib eagerly)."""
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

