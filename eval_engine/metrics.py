"""Behavioral evaluation metrics: tier means, separation delta, QWK, and consistency."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from sklearn.metrics import cohen_kappa_score

TIER_ORDER = (
    "strong",
    "adequate_vague",
    "weak",
    "confidently_wrong",
    "padded_empty",
)


def compute_tier_means(records: Sequence[tuple[str, float]]) -> dict[str, float]:
    """Compute mean normalized score per dataset tier from `(tier, normalized_score)` pairs."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for tier, score in records:
        buckets[tier].append(float(score))

    ordered: dict[str, float] = {}
    for tier in TIER_ORDER:
        if buckets[tier]:
            ordered[tier] = round(sum(buckets[tier]) / len(buckets[tier]), 4)
    for tier, vals in buckets.items():
        if tier not in ordered and vals:
            ordered[tier] = round(sum(vals) / len(vals), 4)
    return ordered


def compute_separation_delta(tier_means: dict[str, float]) -> float | None:
    """Compute `adequate_vague_mean - confidently_wrong_mean` (positive means calibration wins)."""
    if "adequate_vague" not in tier_means or "confidently_wrong" not in tier_means:
        return None
    return round(tier_means["adequate_vague"] - tier_means["confidently_wrong"], 4)


def compute_quadratic_kappa(
    primary_scores: Sequence[int],
    secondary_scores: Sequence[int],
    labels: Sequence[int] = (0, 1, 2, 3),
) -> float | None:
    """Compute quadratically weighted Cohen's kappa between two models on 0-3 ordinal scores."""
    if len(primary_scores) != len(secondary_scores):
        raise ValueError(
            f"Score lists must have equal length, got {len(primary_scores)} and {len(secondary_scores)}"
        )
    if not primary_scores:
        return None
    if len(set(primary_scores)) == 1 and set(primary_scores) == set(secondary_scores):
        return 1.0

    kappa = float(
        cohen_kappa_score(
            list(primary_scores),
            list(secondary_scores),
            labels=list(labels),
            weights="quadratic",
        )
    )
    if math.isnan(kappa):
        return None
    return round(kappa, 4)


def compute_weakest_dimension_consistency(
    run_a_weakest: Sequence[str],
    run_b_weakest: Sequence[str],
) -> float | None:
    """Compute exact-match rate of `weakest_dimension` across repeated runs."""
    if len(run_a_weakest) != len(run_b_weakest):
        raise ValueError(
            f"Run lists must have equal length, got {len(run_a_weakest)} and {len(run_b_weakest)}"
        )
    if not run_a_weakest:
        return None
    matches = sum(1 for a, b in zip(run_a_weakest, run_b_weakest) if a == b)
    return round(matches / len(run_a_weakest), 4)
