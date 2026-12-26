"""Learning-rate schedule: linear warmup followed by cosine decay."""
from __future__ import annotations

import math
from typing import Any, Dict


class CosineWithWarmup:
    """Step-indexed schedule. lr_at(step) is called before optimizer step `step`.

    - Warmup: step 0..warmup_steps-1 rises linearly from base_lr/warmup_steps to base_lr.
    - Decay: cosine from base_lr down to base_lr * min_lr_ratio at the last step.
    """

    def __init__(
        self,
        base_lr: float,
        total_steps: int,
        warmup_fraction: float = 0.03,
        min_lr_ratio: float = 0.1,
    ):
        if total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if not (0.0 <= warmup_fraction < 1.0):
            raise ValueError("warmup_fraction must be in [0, 1)")
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.base_lr = float(base_lr)
        self.total_steps = int(total_steps)
        self.warmup_fraction = float(warmup_fraction)
        self.min_lr_ratio = float(min_lr_ratio)
        self.warmup_steps = int(round(self.total_steps * self.warmup_fraction)) if warmup_fraction > 0 else 0
        self.warmup_steps = min(self.warmup_steps, max(self.total_steps - 1, 0))

    def lr_at(self, step: int) -> float:
        if step < 0:
            raise ValueError("step must be >= 0")
        step = min(step, self.total_steps - 1)
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.base_lr * float(step + 1) / float(self.warmup_steps)
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, float(step - self.warmup_steps) / float(decay_steps))
        coeff = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.base_lr * coeff


def build_scheduler(training_cfg: Dict[str, Any], total_steps: int) -> CosineWithWarmup:
    sched_cfg = training_cfg["scheduler"]
    if str(sched_cfg.get("name", "cosine")).lower() != "cosine":
        raise ValueError(f"Unsupported scheduler: {sched_cfg.get('name')}")
    return CosineWithWarmup(
        base_lr=float(training_cfg["optimizer"]["lr"]),
        total_steps=total_steps,
        warmup_fraction=float(sched_cfg.get("warmup_fraction", 0.03)),
        min_lr_ratio=float(sched_cfg.get("min_lr_ratio", 0.1)),
    )
