"""Statistics for comparing model outcomes across encoding conditions.

Every condition is evaluated on the *same* items, so all comparisons here are
paired. That matters twice over:

1. Net accuracy delta can be ~0 while a large fraction of individual answers
   change. `flip_stats` reports that churn separately, because a benchmark whose
   aggregate score is stable under re-encoding may still be unreliable per-item.
2. A ranking change between two models is only evidence if both orderings are
   themselves significant. `ranking_comparison` therefore separates raw
   inversions from significant ones; only the latter support a claim that
   encoding reorders models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .config import BOOTSTRAP_ALPHA, BOOTSTRAP_RESAMPLES


@dataclass(frozen=True)
class ItemOutcome:
    """Whether one benchmark item was answered correctly under one condition."""

    item_id: str
    correct: bool


@dataclass(frozen=True)
class ConfidenceInterval:
    low: float
    high: float
    alpha: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0


@dataclass(frozen=True)
class FlipStats:
    """Paired comparison of one condition against the reference condition."""

    n_paired: int
    ref_accuracy: float
    var_accuracy: float
    delta: float
    correct_to_wrong: int
    wrong_to_correct: int
    flip_rate: float
    mcnemar_p: float
    delta_ci: ConfidenceInterval

    @property
    def is_significant(self) -> bool:
        return self.mcnemar_p < BOOTSTRAP_ALPHA


def accuracy(outcomes: tuple[ItemOutcome, ...]) -> float:
    """Fraction of items answered correctly. Raises ValueError if empty."""
    if not outcomes:
        raise ValueError("cannot compute accuracy over zero outcomes")
    return sum(o.correct for o in outcomes) / len(outcomes)


def align(
    reference: tuple[ItemOutcome, ...],
    variant: tuple[ItemOutcome, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Align two outcome sets by item_id, returning parallel boolean arrays.

    Raises ValueError if either set has duplicate ids or if the id sets differ.
    Silently dropping unmatched items would bias every downstream statistic, so
    a mismatch is treated as a caller error rather than repaired here.
    """
    ref_map = {o.item_id: o.correct for o in reference}
    var_map = {o.item_id: o.correct for o in variant}
    if len(ref_map) != len(reference):
        raise ValueError("reference contains duplicate item_ids")
    if len(var_map) != len(variant):
        raise ValueError("variant contains duplicate item_ids")
    if ref_map.keys() != var_map.keys():
        missing = ref_map.keys() ^ var_map.keys()
        raise ValueError(
            f"reference and variant cover different items; {len(missing)} differ, "
            f"e.g. {sorted(missing)[:5]}"
        )
    ids = sorted(ref_map)
    return (
        np.array([ref_map[i] for i in ids], dtype=bool),
        np.array([var_map[i] for i in ids], dtype=bool),
    )


def _mcnemar_exact(correct_to_wrong: int, wrong_to_correct: int) -> float:
    """Exact (binomial) McNemar test on the discordant pairs.

    The exact form is used rather than the chi-square approximation because
    discordant counts are often small at the per-condition sample sizes here.
    """
    discordant = correct_to_wrong + wrong_to_correct
    if discordant == 0:
        return 1.0
    return float(
        stats.binomtest(correct_to_wrong, discordant, 0.5, alternative="two-sided").pvalue
    )


def paired_bootstrap_delta_ci(
    ref: np.ndarray,
    var: np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = 0,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for (var accuracy - ref accuracy).

    Items are resampled jointly so the pairing is preserved.
    """
    if ref.shape != var.shape:
        raise ValueError(f"shape mismatch: {ref.shape} vs {var.shape}")
    if ref.size == 0:
        raise ValueError("cannot bootstrap over zero items")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ref.size, size=(resamples, ref.size))
    deltas = var[idx].mean(axis=1) - ref[idx].mean(axis=1)
    low, high = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return ConfidenceInterval(low=float(low), high=float(high), alpha=alpha)


def flip_stats(
    reference: tuple[ItemOutcome, ...],
    variant: tuple[ItemOutcome, ...],
    *,
    seed: int = 0,
) -> FlipStats:
    """Full paired comparison of a variant condition against the reference."""
    ref, var = align(reference, variant)
    correct_to_wrong = int(np.sum(ref & ~var))
    wrong_to_correct = int(np.sum(~ref & var))
    n = int(ref.size)
    return FlipStats(
        n_paired=n,
        ref_accuracy=float(ref.mean()),
        var_accuracy=float(var.mean()),
        delta=float(var.mean() - ref.mean()),
        correct_to_wrong=correct_to_wrong,
        wrong_to_correct=wrong_to_correct,
        flip_rate=(correct_to_wrong + wrong_to_correct) / n,
        mcnemar_p=_mcnemar_exact(correct_to_wrong, wrong_to_correct),
        delta_ci=paired_bootstrap_delta_ci(ref, var, seed=seed),
    )
