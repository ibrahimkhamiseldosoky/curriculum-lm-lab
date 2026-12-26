"""Common sampler interface.

The training loop asks every sampler for example (block) IDs. All arms share
the same training loop; only the sampler differs.
"""
from __future__ import annotations

import abc
from typing import Any, Dict

import numpy as np


class Sampler(abc.ABC):
    def __init__(self, num_examples: int, seed: int):
        if num_examples <= 0:
            raise ValueError("num_examples must be positive")
        self.num_examples = int(num_examples)
        self.seed = int(seed)

    @abc.abstractmethod
    def next_ids(self, n: int) -> np.ndarray:
        """Return the next n example IDs (int64 array of length n)."""

    @abc.abstractmethod
    def state_dict(self) -> Dict[str, Any]:
        """Complete sampler state for checkpointing/resume."""

    @abc.abstractmethod
    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore sampler state from a checkpoint."""

    def on_eval(self, step: int, tokens_seen: int) -> None:
        """Hook called after each periodic evaluation (used by adaptive samplers)."""

    def stats(self) -> Dict[str, Any]:
        """Sampler statistics for logging (probability entropy, state, ...)."""
        return {"type": type(self).__name__, "num_examples": self.num_examples, "seed": self.seed}
