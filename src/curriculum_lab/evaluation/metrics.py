"""Metrics helpers: exposure tracking, memory usage, summary statistics."""
from __future__ import annotations

import ctypes
import os
from typing import Any, Dict

import numpy as np


def current_rss_mb() -> float:
    """Resident set size of this process in MB."""
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PMC()
            counters.cb = ctypes.sizeof(_PMC)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(ru) / 1024.0
    except Exception:
        return float("nan")


class ExposureTracker:
    """Counts how often each training example (block) is drawn."""

    def __init__(self, num_examples: int):
        self.num_examples = int(num_examples)
        self.counts = np.zeros(self.num_examples, dtype=np.int64)

    def update(self, ids) -> None:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size:
            np.add.at(self.counts, ids, 1)

    def summary(self) -> Dict[str, Any]:
        counts = self.counts
        total = int(counts.sum())
        n = self.num_examples
        if total == 0:
            return {
                "unique_examples_seen": 0,
                "fraction_examples_seen": 0.0,
                "total_draws": 0,
                "exposure_entropy_nats": 0.0,
                "max_exposure": 0,
                "min_exposure": 0,
                "examples_seen_once": 0,
                "examples_never_seen": n,
            }
        seen = counts > 0
        n_seen = int(seen.sum())
        freq = counts[seen].astype(np.float64) / float(total)
        entropy = float(-(freq * np.log(freq)).sum())
        mean = float(total) / float(n)
        return {
            "unique_examples_seen": n_seen,
            "fraction_examples_seen": float(n_seen) / float(n),
            "total_draws": total,
            "exposure_entropy_nats": entropy,
            "max_exposure": int(counts.max()),
            "min_exposure": int(counts.min()),
            "max_over_mean_exposure": float(counts.max() / mean) if mean > 0 else 0.0,
            "examples_seen_once": int((counts == 1).sum()),
            "examples_never_seen": int((counts == 0).sum()),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {"num_examples": self.num_examples, "counts": self.counts.copy()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if int(state["num_examples"]) != self.num_examples:
            raise ValueError("ExposureTracker num_examples mismatch")
        self.counts = np.asarray(state["counts"], dtype=np.int64).copy()
