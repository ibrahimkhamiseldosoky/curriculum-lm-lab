"""Model A sampler: conventional random shuffling with a new order each epoch."""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from .base import Sampler


class ShuffledSampler(Sampler):
    """Draws every example exactly once per epoch, in a fresh random order each epoch.

    A draw that crosses an epoch boundary continues with the next epoch's
    permutation, so no example is skipped and no example is drawn twice in one
    epoch. This is the standard "shuffle the dataset, drop nothing" behaviour.
    """

    def __init__(self, num_examples: int, seed: int):
        super().__init__(num_examples, seed)
        self.rng = np.random.default_rng(self.seed)
        self.epoch = 0
        self.cursor = 0
        self.permutation = self.rng.permutation(self.num_examples).astype(np.int64)
        self.examples_returned = 0
        self.epochs_completed = 0

    def _refill(self) -> None:
        self.epoch += 1
        self.epochs_completed += 1
        self.permutation = self.rng.permutation(self.num_examples).astype(np.int64)
        self.cursor = 0

    def next_ids(self, n: int) -> np.ndarray:
        if n < 0:
            raise ValueError("n must be non-negative")
        pieces = []
        remaining = int(n)
        while remaining > 0:
            if self.cursor >= self.num_examples:
                self._refill()
            take = min(remaining, self.num_examples - self.cursor)
            pieces.append(self.permutation[self.cursor : self.cursor + take])
            self.cursor += take
            remaining -= take
        out = np.concatenate(pieces).astype(np.int64) if pieces else np.zeros(0, dtype=np.int64)
        self.examples_returned += int(n)
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "shuffled",
            "num_examples": self.num_examples,
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "epoch": self.epoch,
            "epochs_completed": self.epochs_completed,
            "cursor": self.cursor,
            "permutation": self.permutation.copy(),
            "examples_returned": self.examples_returned,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("type") != "shuffled":
            raise ValueError(f"Wrong sampler state type: {state.get('type')}")
        if int(state["num_examples"]) != self.num_examples:
            raise ValueError("Sampler state num_examples mismatch")
        self.rng.bit_generator.state = state["rng_state"]
        self.epoch = int(state["epoch"])
        self.epochs_completed = int(state["epochs_completed"])
        self.cursor = int(state["cursor"])
        self.permutation = np.asarray(state["permutation"], dtype=np.int64).copy()
        self.examples_returned = int(state["examples_returned"])

    def stats(self) -> Dict[str, Any]:
        return {
            "type": "shuffled",
            "distribution_entropy_nats": math.log(self.num_examples),
            "epoch": self.epoch,
            "epochs_completed": self.epochs_completed,
            "cursor": self.cursor,
            "examples_returned": self.examples_returned,
        }
