"""Model C sampler: hard-to-easy (anti-curriculum) over frozen difficulty buckets."""
from __future__ import annotations

from .curriculum import InterpolatedCurriculumSampler


class HardToEasySampler(InterpolatedCurriculumSampler):
    sampler_type = "hard_to_easy"
