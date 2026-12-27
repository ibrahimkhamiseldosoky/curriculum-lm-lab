"""Paired statistics and pre-registered decision rules.

Protocol v1.0 fixes n = 3 paired seeds, a two-sided paired t-test (df = 2,
critical |t| = 4.303) and an exact two-sided sign test. With df = 2 the
Student-t two-sided p-value has the closed form

    p = 1 - |t| / sqrt(t^2 + 2)

so the analysis needs only the standard library.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

PRACTICAL_THRESHOLD_NATS = 0.02
ALPHA = 0.05
T_CRIT_DF2_975 = 4.302652729911275


def mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("mean() of empty sequence")
    return float(sum(vals) / len(vals))


def sample_sd(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    n = len(vals)
    if n < 2:
        raise ValueError("sample_sd requires at least two observations")
    m = mean(vals)
    return float(math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)))


def two_sided_t_p_df2(t_stat: float) -> float:
    """Exact two-sided p-value for Student-t with df = 2."""
    t = float(t_stat)
    if math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0
    return float(1.0 - abs(t) / math.sqrt(t * t + 2.0))


def sign_test_two_sided(diffs: Sequence[float]) -> float:
    """Exact two-sided sign-test p-value; zero differences are excluded."""
    pos = sum(1 for d in diffs if float(d) > 0.0)
    neg = sum(1 for d in diffs if float(d) < 0.0)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, j) for j in range(0, k + 1)) / float(2 ** n)
    return float(min(1.0, 2.0 * tail))


def summarize_differences(diffs: Sequence[float]) -> Dict[str, Any]:
    """Summary statistics for paired differences.

    Inputs are improvements in loss: positive values mean the alternative
    arm has lower loss (is better) than the baseline.
    """
    vals = [float(d) for d in diffs]
    if not vals:
        raise ValueError("summarize_differences requires at least one value")
    n = len(vals)
    m = mean(vals)
    sd = sample_sd(vals) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    if se > 0.0:
        t_stat: Optional[float] = m / se
        p_value: Optional[float] = two_sided_t_p_df2(t_stat)
        ci_low = m - T_CRIT_DF2_975 * se
        ci_high = m + T_CRIT_DF2_975 * se
    else:
        if m == 0.0:
            t_stat = 0.0
            p_value = 1.0
        else:
            t_stat = math.copysign(math.inf, m)
            p_value = 0.0
        ci_low = m
        ci_high = m
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "se": se,
        "min": min(vals),
        "max": max(vals),
        "t": t_stat,
        "p": p_value,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "k_positive": sum(1 for d in vals if d > 0.0),
        "k_negative": sum(1 for d in vals if d < 0.0),
        "k_zero": sum(1 for d in vals if d == 0.0),
        "sign_test_p": sign_test_two_sided(vals),
        "diffs": vals,
    }


def decide_hypothesis(stat: Mapping[str, Any]) -> str:
    """Apply the frozen protocol v1.0 decision rule (arm X vs baseline A)."""
    m = float(stat["mean"])
    diffs = [float(d) for d in stat["diffs"]]
    p = stat.get("p")
    all_positive = bool(diffs) and all(d > 0.0 for d in diffs)
    all_negative = bool(diffs) and all(d < 0.0 for d in diffs)
    if m <= -PRACTICAL_THRESHOLD_NATS and all_negative:
        return "Contrary"
    if (
        m >= PRACTICAL_THRESHOLD_NATS
        and all_positive
        and p is not None
        and float(p) < ALPHA
    ):
        return "Supported"
    if all_positive and m > 0.0:
        return "Suggestive"
    return "Not supported"


def paired_contrast(
    a_by_seed: Mapping[int, float],
    x_by_seed: Mapping[int, float],
    seeds: Sequence[int],
    alternative_name: str = "X",
    baseline_name: str = "A",
) -> Dict[str, Any]:
    """Paired contrast I_X(s) = L_A(s) - L_X(s) (positive = X improves)."""
    seeds = [int(s) for s in seeds]
    diffs = [float(a_by_seed[s]) - float(x_by_seed[s]) for s in seeds]
    out = summarize_differences(diffs)
    out["alternative"] = alternative_name
    out["baseline"] = baseline_name
    out["per_seed"] = [
        {
            "seed": int(s),
            "baseline_loss": float(a_by_seed[s]),
            "alternative_loss": float(x_by_seed[s]),
            "improvement": float(a_by_seed[s]) - float(x_by_seed[s]),
        }
        for s in seeds
    ]
    out["decision"] = decide_hypothesis(out)
    return out


def summarize_values(values: Sequence[float]) -> Dict[str, Any]:
    """Descriptive mean/SD/min/max/count for a set of run values."""
    vals = [float(v) for v in values]
    return {
        "n": len(vals),
        "mean": mean(vals),
        "sd": sample_sd(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "values": vals,
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Ranks with tied values assigned their average rank (1-based)."""
    indexed = sorted(enumerate(float(v) for v in values), key=lambda kv: kv[1])
    ranks = [0.0] * len(indexed)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    """Pearson product-moment correlation (descriptive, no p-value)."""
    x = [float(v) for v in xs]
    y = [float(v) for v in ys]
    if len(x) != len(y):
        raise ValueError("pearson_correlation requires equal-length inputs")
    n = len(x)
    if n < 3:
        return {"n": n, "r": None, "note": "fewer than 3 observations"}
    mx, my = mean(x), mean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    syy = sum((v - my) ** 2 for v in y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    if sxx <= 0.0 or syy <= 0.0:
        return {"n": n, "r": None, "note": "zero variance in one variable"}
    return {"n": n, "r": float(sxy / math.sqrt(sxx * syy))}


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    """Spearman rank correlation on average ranks (descriptive, no p-value)."""
    x = [float(v) for v in xs]
    y = [float(v) for v in ys]
    if len(x) != len(y):
        raise ValueError("spearman_correlation requires equal-length inputs")
    if len(x) < 3:
        return {"n": len(x), "rho": None, "note": "fewer than 3 observations"}
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    res = pearson_correlation(rx, ry)
    return {"n": res["n"], "rho": res.get("r"), **({"note": res["note"]} if "note" in res else {})}
