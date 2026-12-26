"""AdamW with standard weight-decay parameter grouping."""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


def build_optimizer(model: nn.Module, training_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = training_cfg["optimizer"]
    if str(opt_cfg.get("name", "adamw")).lower() != "adamw":
        raise ValueError(f"Unsupported optimizer: {opt_cfg.get('name')}")
    weight_decay = float(opt_cfg["weight_decay"])

    decay_params = []
    no_decay_params = []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    betas = tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.95]))
    return torch.optim.AdamW(
        param_groups,
        lr=float(opt_cfg["lr"]),
        betas=betas,
        eps=float(opt_cfg.get("eps", 1e-8)),
        foreach=True,
    )
