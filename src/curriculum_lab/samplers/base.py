"""Common sampler interface.

The training loop asks every sampler for example (block) IDs. All arms share
the same training loop; only the sampler differs.
"""
from __future__ import annotations

import abc
from typing import Any, Dict, Optional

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

    def probe_sets(self) -> Optional[Dict[str, np.ndarray]]:
        """Train-only probe block IDs per bucket, or None if probes are not needed.

        Contract (enforced by the training loop):

        - IDs refer to training-split blocks only and must be identical at
          every call; the loop stops if the set changes during a run.
        - Probe blocks are never used for gradient updates; the loop stops if
          ``next_ids`` returns a probe block.
        - Buckets are disjoint and must hold enough blocks for a stable loss
          estimate (``evaluation.min_probe_blocks_per_bucket``).
        - Use ``samplers.probes.select_probe_sets`` with a fixed probe seed so
          the probe sets are the same for every arm, run and run seed.

        For each returned bucket the loop evaluates the model on those blocks
        (no grad, eval mode, no dropout, fixed block order) and passes the
        token-weighted mean NLL to ``on_eval`` as ``probe_losses``. A sampler
        that returns None gets ``probe_losses=None``.
        """
        return None

    def probe_info(self) -> Dict[str, Any]:
        """Describe how the probe sets were built (required when ``probe_sets()`` is set).

        Required keys:

        - ``seed``: fixed probe seed (not the run seed).
        - ``blocks_per_bucket``: number of probe blocks selected per bucket.
        - ``candidate_buckets_sha1``: fingerprint of the frozen candidate
          bucket map, from ``samplers.probes.bucket_map_fingerprint``.

        The loop checks these against the shared ``probe`` config and stores
        them in checkpoints, logs and summaries.
        """
        return {}

    def on_train_start(self, total_steps: int, tokens_per_step: int, context_length: int) -> None:
        """Optional hook called once by the shared loop before training starts.

        Gives probability schedules the exact training horizon without reading
        loop internals. Samplers without a time-based schedule ignore it.
        """

    def on_eval(
        self,
        step: int,
        tokens_seen: int,
        probe_losses: Optional[Dict[str, float]] = None,
    ) -> None:
        """Hook called after each periodic evaluation.

        ``probe_losses`` maps each bucket name from ``probe_sets()`` to the
        model's current mean NLL on that probe set, or is None if this sampler
        does not declare probe sets.
        """

    def stats(self) -> Dict[str, Any]:
        """Sampler statistics for logging (probability entropy, state, ...)."""
        return {"type": type(self).__name__, "num_examples": self.num_examples, "seed": self.seed}
