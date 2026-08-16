"""Family-wise error control across the grid of paired comparisons.

The pilot runs one McNemar test per (condition, model) pair. Judged individually
at 0.05, eight such tests carry roughly a one-in-three chance of at least one
false positive — which is the same order as the effect the study is looking for,
so an uncorrected "significant" result here would not be evidence of anything.

Holm-Bonferroni is used rather than plain Bonferroni because it is uniformly more
powerful at the same family-wise error rate, and rather than Benjamini-Hochberg
because the claim is about specific conditions rather than about a tolerable
proportion of false discoveries. It makes no independence assumption, which
matters: every condition is compared against the same reference, so the tests are
positively correlated by construction.
"""

from __future__ import annotations


def _validate(pvalues: dict[str, float]) -> None:
    for name, value in pvalues.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name}: {value} is not a p-value in [0, 1]")


def holm_adjusted(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, keyed as the input was.

    Adjusted values are directly comparable to the unadjusted threshold: a value
    below alpha means the result survives correction. Monotonicity is enforced by
    a running maximum, so a larger raw p never adjusts below a smaller one.
    """
    _validate(pvalues)
    if not pvalues:
        return {}

    ordered = sorted(pvalues.items(), key=lambda pair: pair[1])
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for position, (name, value) in enumerate(ordered):
        scaled = (total - position) * value
        running_max = max(running_max, scaled)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def significant_after_correction(
    pvalues: dict[str, float], *, alpha: float = 0.05
) -> tuple[str, ...]:
    """Names whose adjusted p-value is below `alpha`, most significant first."""
    adjusted = holm_adjusted(pvalues)
    survivors = [name for name, value in adjusted.items() if value < alpha]
    return tuple(sorted(survivors, key=lambda name: adjusted[name]))
