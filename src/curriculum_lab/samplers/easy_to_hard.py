"""Model B sampler: easy-to-hard curriculum over frozen difficulty buckets."""
from __future__ import annotations

from .curriculum import InterpolatedCurriculumSampler


class EasyToHardSampler(InterpolatedCurriculumSampler):
    sampler_type = "easy_to_hard"
