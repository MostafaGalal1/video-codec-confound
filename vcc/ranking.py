"""Whether the encoding of a benchmark changes how models rank against each other.

This is the claim with real consequences: if model A beats model B on one
encoding of a benchmark and loses on another, then published comparisons that
did not control encoding are not decidable from the numbers alone.

The bar for asserting that is deliberately high. A raw inversion — the sign of
(acc_a - acc_b) flipping between conditions — is cheap and mostly noise at pilot
sample sizes. `Inversion.is_significant` additionally requires that both
orderings are themselves significant under a paired test, which is the only
version of the finding worth reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from scipy import stats

from .config import BOOTSTRAP_ALPHA
from .metrics import ItemOutcome, _mcnemar_exact, align

ModelOutcomes = dict[str, tuple[ItemOutcome, ...]]


@dataclass(frozen=True)
class Inversion:
    """One model pair whose ordering differs between reference and variant."""

    model_a: str
    model_b: str
    reference_delta: float
    variant_delta: float
    reference_p: float
    variant_p: float
    alpha: float = BOOTSTRAP_ALPHA

    @property
    def is_significant(self) -> bool:
        """True only if both orderings are individually significant."""
        return self.reference_p < self.alpha and self.variant_p < self.alpha

    def describe(self) -> str:
        winner_ref = self.model_a if self.reference_delta > 0 else self.model_b
        winner_var = self.model_a if self.variant_delta > 0 else self.model_b
        marker = "SIGNIFICANT" if self.is_significant else "not significant"
        return (
            f"{self.model_a} vs {self.model_b}: {winner_ref} wins on reference "
            f"(d={self.reference_delta:+.4f}, p={self.reference_p:.4g}), "
            f"{winner_var} wins on variant "
            f"(d={self.variant_delta:+.4f}, p={self.variant_p:.4g}) [{marker}]"
        )


@dataclass(frozen=True)
class RankingComparison:
    condition: str
    kendall_tau: float
    inversions: tuple[Inversion, ...]

    @property
    def significant_inversions(self) -> tuple[Inversion, ...]:
        return tuple(i for i in self.inversions if i.is_significant)

    @property
    def ordering_is_stable(self) -> bool:
        return len(self.inversions) == 0


def _pair_delta(
    outcomes_a: tuple[ItemOutcome, ...],
    outcomes_b: tuple[ItemOutcome, ...],
) -> tuple[float, float]:
    """Accuracy difference (a - b) and its paired McNemar p-value.

    Both models answer the same items, so the comparison is paired in exactly
    the same way a cross-condition comparison is.
    """
    arr_a, arr_b = align(outcomes_a, outcomes_b)
    a_beats_b = int((arr_a & ~arr_b).sum())
    b_beats_a = int((~arr_a & arr_b).sum())
    delta = float(arr_a.mean() - arr_b.mean())
    return delta, _mcnemar_exact(a_beats_b, b_beats_a)


def _validate_models(reference: ModelOutcomes, variant: ModelOutcomes) -> list[str]:
    if reference.keys() != variant.keys():
        missing = reference.keys() ^ variant.keys()
        raise ValueError(f"model sets differ between conditions: {sorted(missing)}")
    models = sorted(reference)
    if len(models) < 2:
        raise ValueError("ranking comparison needs at least 2 models")
    return models


def ranking_comparison(
    condition: str,
    reference: ModelOutcomes,
    variant: ModelOutcomes,
) -> RankingComparison:
    """Compare model ordering under `variant` against the reference condition.

    `reference` and `variant` map model name to that model's per-item outcomes,
    and must cover the same models and the same items.
    """
    models = _validate_models(reference, variant)

    inversions: list[Inversion] = []
    for model_a, model_b in combinations(models, 2):
        ref_delta, ref_p = _pair_delta(reference[model_a], reference[model_b])
        var_delta, var_p = _pair_delta(variant[model_a], variant[model_b])
        # A delta of exactly zero has no ordering to invert.
        if ref_delta == 0.0 or var_delta == 0.0:
            continue
        if (ref_delta > 0) != (var_delta > 0):
            inversions.append(
                Inversion(
                    model_a=model_a,
                    model_b=model_b,
                    reference_delta=ref_delta,
                    variant_delta=var_delta,
                    reference_p=ref_p,
                    variant_p=var_p,
                )
            )

    ref_scores = [sum(o.correct for o in reference[m]) / len(reference[m]) for m in models]
    var_scores = [sum(o.correct for o in variant[m]) / len(variant[m]) for m in models]
    tau = stats.kendalltau(ref_scores, var_scores).statistic
    # kendalltau returns nan when a ranking is fully tied; report that as 1.0
    # (no observed reordering) rather than propagating nan into the report.
    tau_value = 1.0 if tau != tau else float(tau)

    return RankingComparison(
        condition=condition,
        kendall_tau=tau_value,
        inversions=tuple(inversions),
    )
