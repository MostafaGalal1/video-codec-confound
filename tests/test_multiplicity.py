"""Tests for multiple-comparison correction.

The pilot runs one McNemar test per (condition, model) pair. At eight tests and
an uncorrected threshold of 0.05, the chance of at least one false positive is
about a third — enough to manufacture the paper's headline claim out of noise.
Holm-Bonferroni controls the family-wise error rate without assuming the tests
are independent, which they are not: every condition is compared against the
same reference.
"""

from __future__ import annotations

import pytest

from vcc.multiplicity import holm_adjusted, significant_after_correction


class TestHolmAdjusted:
    def test_a_single_test_is_unchanged(self):
        assert holm_adjusted({"a": 0.04}) == {"a": pytest.approx(0.04)}

    def test_smallest_p_is_scaled_by_the_family_size(self):
        # Three tests: the smallest is multiplied by 3.
        adjusted = holm_adjusted({"a": 0.01, "b": 0.5, "c": 0.6})
        assert adjusted["a"] == pytest.approx(0.03)

    def test_later_tests_are_scaled_by_a_smaller_factor(self):
        # Step-down: the second smallest is multiplied by 2, not 3.
        adjusted = holm_adjusted({"a": 0.001, "b": 0.02, "c": 0.6})
        assert adjusted["b"] == pytest.approx(0.04)

    def test_adjusted_values_never_exceed_one(self):
        adjusted = holm_adjusted({"a": 0.5, "b": 0.6, "c": 0.9})
        assert all(value <= 1.0 for value in adjusted.values())

    def test_adjusted_values_are_monotone_in_the_original_order(self):
        # Holm enforces monotonicity: a larger raw p can never adjust to a
        # smaller value than a smaller raw p.
        raw = {"a": 0.01, "b": 0.011, "c": 0.012, "d": 0.9}
        adjusted = holm_adjusted(raw)
        ordered = [adjusted[k] for k in sorted(raw, key=lambda k: raw[k])]
        assert ordered == sorted(ordered)

    def test_adjusted_is_never_below_raw(self):
        raw = {"a": 0.01, "b": 0.2, "c": 0.3}
        adjusted = holm_adjusted(raw)
        assert all(adjusted[k] >= raw[k] for k in raw)

    def test_every_key_is_preserved(self):
        raw = {"crf23:m1": 0.01, "crf40:m2": 0.2}
        assert set(holm_adjusted(raw)) == set(raw)

    def test_empty_input_returns_empty(self):
        assert holm_adjusted({}) == {}

    def test_rejects_a_p_value_outside_the_unit_interval(self):
        with pytest.raises(ValueError, match="not a p-value"):
            holm_adjusted({"a": 1.4})


class TestSignificantAfterCorrection:
    def test_a_strong_result_survives_correction(self):
        raw = {"a": 0.0001, "b": 0.5, "c": 0.6, "d": 0.7}
        assert significant_after_correction(raw) == ("a",)

    def test_a_marginal_result_does_not_survive(self):
        # 0.04 alone would pass at 0.05; against eight tests it does not.
        raw = {f"t{i}": p for i, p in enumerate([0.04, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])}
        assert significant_after_correction(raw) == ()

    def test_results_are_returned_most_significant_first(self):
        raw = {"a": 0.001, "b": 0.0001, "c": 0.9}
        assert significant_after_correction(raw) == ("b", "a")

    def test_nothing_significant_returns_empty(self):
        assert significant_after_correction({"a": 0.9, "b": 0.8}) == ()

    def test_threshold_is_configurable(self):
        raw = {"a": 0.02, "b": 0.9}
        assert significant_after_correction(raw, alpha=0.1) == ("a",)
        assert significant_after_correction(raw, alpha=0.01) == ()
