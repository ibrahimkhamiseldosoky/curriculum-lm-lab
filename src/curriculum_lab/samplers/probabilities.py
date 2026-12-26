"""Numerical helpers for bucket sampling distributions.

Every sampler that produces bucket probabilities goes through these helpers so
that finite, non-negative, normalised distributions with floors and caps are
enforced in one place.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

DEFAULT_SUM_TOL = 1e-6


def validate_distribution(
    probs: Iterable[float],
    size: Optional[int] = None,
    name: str = "distribution",
    tol: float = DEFAULT_SUM_TOL,
) -> np.ndarray:
    """Return ``probs`` as a float64 vector after checking it is a distribution.

    Rules: one-dimensional, non-empty, all finite, all non-negative, sums to 1
    within ``tol``. Raises ``ValueError`` otherwise.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if size is not None and arr.size != int(size):
        raise ValueError(f"{name} has {arr.size} entries; expected {int(size)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} contains negative probabilities")
    total = float(arr.sum())
    if abs(total - 1.0) > tol:
        raise ValueError(f"{name} must sum to 1 (got {total!r})")
    return arr.copy()


def normalize_weights(weights: Iterable[float], name: str = "weights") -> np.ndarray:
    """Normalise non-negative finite weights, falling back to uniform on zeros.

    Negative or non-finite weights count as zero. If nothing positive remains
    the uniform distribution is returned. Scaling by the maximum positive
    weight prevents overflow for extreme inputs.
    """
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    max_val = float(clean.max(initial=0.0))
    if max_val <= 0.0:
        return np.full(arr.size, 1.0 / float(arr.size), dtype=np.float64)
    scaled = clean / max_val
    total = float(scaled.sum())
    if not math.isfinite(total) or total <= 0.0:
        return np.full(arr.size, 1.0 / float(arr.size), dtype=np.float64)
    out = scaled / total
    return validate_distribution(out, size=arr.size, name=name)


def progress_to_distribution(progress: Iterable[float]) -> np.ndarray:
    """Convert learning-progress values into a bucket distribution.

    Only positive progress counts as a preference for a bucket:
    ``w_i = max(progress_i, 0)``. Negative, NaN and infinite values become 0.
    If no bucket has positive progress (all zero / all negative / all invalid)
    the fallback is uniform. The result is always a valid distribution.
    """
    arr = np.asarray(progress, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("progress must be a non-empty one-dimensional array")
    return normalize_weights(np.maximum(arr, 0.0), name="progress distribution")


def mix_with_uniform(probs: Iterable[float], alpha: float) -> np.ndarray:
    """Mix a bucket distribution with uniform: ``(1-alpha)*p + alpha/K``."""
    p = validate_distribution(probs, name="progress distribution")
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"uniform mixing alpha must be in [0, 1] (got {alpha!r})")
    uniform = np.full(p.size, 1.0 / float(p.size), dtype=np.float64)
    out = (1.0 - alpha) * p + alpha * uniform
    return validate_distribution(out, size=p.size, name="mixed distribution")


def apply_floor_cap(probs: Iterable[float], floor: float, cap: float) -> np.ndarray:
    """Project a distribution onto ``floor <= p_i <= cap`` while preserving sum 1.

    The bounds must be feasible: ``K*floor <= 1 <= K*cap``. Probability mass
    is redistributed among buckets that still have room (or mass above their
    floor) until the sum returns to 1. Raises ``ValueError`` for infeasible
    bounds or invalid inputs.
    """
    p = validate_distribution(probs, name="input distribution").copy()
    floor = float(floor)
    cap = float(cap)
    if not (math.isfinite(floor) and math.isfinite(cap)):
        raise ValueError("probability floor and cap must be finite")
    if floor < 0.0 or floor > 1.0:
        raise ValueError(f"probability floor must be in [0, 1] (got {floor!r})")
    if cap < 0.0 or cap > 1.0:
        raise ValueError(f"probability cap must be in [0, 1] (got {cap!r})")
    if floor > cap:
        raise ValueError(f"probability floor ({floor}) must not exceed cap ({cap})")
    k = p.size
    if floor * k > 1.0 + 1e-12 or cap * k < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible floor/cap for {k} buckets: need K*floor <= 1 <= K*cap "
            f"(got floor={floor}, cap={cap})"
        )
    p = np.clip(p, floor, cap)
    for _ in range(100):
        diff = 1.0 - float(p.sum())
        if abs(diff) <= 1e-12:
            break
        if diff > 0.0:
            room = cap - p
            total_room = float(room.sum())
            if total_room <= 0.0:
                break
            p = p + diff * (room / total_room)
        else:
            room = p - floor
            total_room = float(room.sum())
            if total_room <= 0.0:
                break
            p = p - (-diff) * (room / total_room)
    p = np.clip(p, floor, cap)
    total = float(p.sum())
    if abs(total - 1.0) > 1e-9:
        raise RuntimeError(f"floor/cap projection failed to normalise (sum={total!r})")
    # Remove floating-point dust so the result passes strict validation.
    if abs(total - 1.0) > 0.0:
        residual = 1.0 - total
        free = (p > floor) & (p < cap)
        candidates = np.flatnonzero(free)
        if residual > 0 and p.max() < cap:
            idx = int(np.argmax(cap - p))
            p[idx] += residual
        elif residual < 0 and p.min() > floor:
            idx = int(np.argmax(p - floor))
            p[idx] += residual
        elif candidates.size:
            p[int(candidates[0])] += residual
        p = np.clip(p, floor, cap)
        total = float(p.sum())
    return validate_distribution(p, size=k, name="floored/capped distribution", tol=1e-9)


def distribution_entropy_nats(probs: Iterable[float]) -> float:
    """Shannon entropy in nats of a bucket distribution (0 for degenerate)."""
    p = validate_distribution(probs, name="distribution")
    nz = p[p > 0.0]
    return float(-(nz * np.log(nz)).sum())
