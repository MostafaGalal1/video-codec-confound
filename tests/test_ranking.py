"""Tests for cross-condition ranking stability."""

from __future__ import annotations

import pytest

from vcc.ranking import ranking_comparison
from tests.test_metrics import outcomes


def model_outcomes(n_correct: int, total: int = 100) -> tuple:
    """Outcomes where the first `n_correct` items are correct.

    Nesting correctness this way makes the discordant counts between two models
    exactly the difference in their scores, which keeps expected p-values
    hand-checkable.
    """
    return outcomes("1" * n_correct + "0" * (total - n_correct))


class TestStableOrdering:
    def test_no_inversion_when_ordering_is_preserved(self):
        reference = {"A": model_outcomes(80), "B": model_outcomes(60)}
        variant = {"A": model_outcomes(70), "B": model_outcomes(50)}
        result = ranking_comparison("crf40", reference, variant)
        assert result.ordering_is_stable
        assert result.kendall_tau == pytest.approx(1.0)

    def test_condition_name_is_carried_through(self):
        reference = {"A": model_outcomes(80), "B": model_outcomes(60)}
        variant = {"A": model_outcomes(70), "B": model_outcomes(50)}
        assert ranking_comparison("gop_fixed_long", reference, variant).condition == (
            "gop_fixed_long"
        )


class TestSignificantInversion:
    """A wins by 20 points on reference; B wins by 20 points on the variant."""

    def setup_method(self):
        reference = {"A": model_outcomes(80), "B": model_outcomes(60)}
        variant = {"A": model_outcomes(60), "B": model_outcomes(80)}
        self.result = ranking_comparison("crf40", reference, variant)

    def test_detects_the_inversion(self):
        assert len(self.result.inversions) == 1
        assert not self.result.ordering_is_stable

    def test_inversion_is_flagged_significant(self):
        assert self.result.significant_inversions == self.result.inversions

    def test_kendall_tau_is_negative(self):
        assert self.result.kendall_tau == pytest.approx(-1.0)

    def test_describe_names_both_winners(self):
        text = self.result.inversions[0].describe()
        assert "SIGNIFICANT" in text
        assert "A" in text and "B" in text


class TestNonSignificantInversion:
    def test_one_item_flip_is_not_reported_as_significant(self):
        # A and B differ by a single item, in opposite directions per condition.
        reference = {"A": model_outcomes(51), "B": model_outcomes(50)}
        variant = {"A": model_outcomes(50), "B": model_outcomes(51)}
        result = ranking_comparison("crf32", reference, variant)
        assert len(result.inversions) == 1
        assert result.significant_inversions == ()


class TestValidation:
    def test_rejects_differing_model_sets(self):
        reference = {"A": model_outcomes(80), "B": model_outcomes(60)}
        variant = {"A": model_outcomes(80), "C": model_outcomes(60)}
        with pytest.raises(ValueError, match="model sets differ"):
            ranking_comparison("crf40", reference, variant)

    def test_rejects_single_model(self):
        single = {"A": model_outcomes(80)}
        with pytest.raises(ValueError, match="at least 2 models"):
            ranking_comparison("crf40", single, single)

    def test_tied_models_produce_no_inversion(self):
        tied = {"A": model_outcomes(50), "B": model_outcomes(50)}
        result = ranking_comparison("crf40", tied, tied)
        assert result.ordering_is_stable
