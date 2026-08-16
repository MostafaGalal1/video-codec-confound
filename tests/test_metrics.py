"""Tests for the paired statistics. Expected values are hand-computed."""

from __future__ import annotations

import numpy as np
import pytest

from vcc.metrics import (
    ItemOutcome,
    _mcnemar_exact,
    accuracy,
    align,
    flip_stats,
    paired_bootstrap_delta_ci,
)


def outcomes(pattern: str, prefix: str = "i") -> tuple[ItemOutcome, ...]:
    """Build outcomes from a string of '1' (correct) and '0' (wrong)."""
    return tuple(
        ItemOutcome(item_id=f"{prefix}{n}", correct=char == "1")
        for n, char in enumerate(pattern)
    )


class TestAccuracy:
    def test_counts_correct_fraction(self):
        assert accuracy(outcomes("11110000")) == 0.5

    def test_all_correct(self):
        assert accuracy(outcomes("111")) == 1.0

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="zero outcomes"):
            accuracy(())


class TestAlign:
    def test_orders_both_sides_by_item_id(self):
        ref = (ItemOutcome("b", True), ItemOutcome("a", False))
        var = (ItemOutcome("a", True), ItemOutcome("b", False))
        ref_arr, var_arr = align(ref, var)
        # sorted ids are [a, b] -> ref = [False, True], var = [True, False]
        assert ref_arr.tolist() == [False, True]
        assert var_arr.tolist() == [True, False]

    def test_rejects_duplicate_reference_ids(self):
        dup = (ItemOutcome("a", True), ItemOutcome("a", False))
        with pytest.raises(ValueError, match="duplicate item_ids"):
            align(dup, outcomes("11"))

    def test_rejects_mismatched_item_sets(self):
        ref = (ItemOutcome("a", True), ItemOutcome("b", True))
        var = (ItemOutcome("a", True), ItemOutcome("c", True))
        with pytest.raises(ValueError, match="different items"):
            align(ref, var)


class TestMcNemarExact:
    def test_no_discordant_pairs_is_p_one(self):
        assert _mcnemar_exact(0, 0) == 1.0

    def test_all_flips_one_direction(self):
        # binomtest(10, 10, 0.5) two-sided == 2 * 0.5**10
        assert _mcnemar_exact(10, 0) == pytest.approx(2 * 0.5**10)

    def test_balanced_flips_is_p_one(self):
        assert _mcnemar_exact(1, 1) == pytest.approx(1.0)

    def test_is_symmetric_in_its_arguments(self):
        assert _mcnemar_exact(7, 2) == pytest.approx(_mcnemar_exact(2, 7))


class TestFlipStats:
    """Reference: 8/10 correct. Variant: 7/10 correct, with 3 answers changed.

    ref  = 1111111100
    var  = 1111110010
    i6,i7: correct -> wrong (2).  i8: wrong -> correct (1).
    """

    def setup_method(self):
        self.stats = flip_stats(outcomes("1111111100"), outcomes("1111110010"))

    def test_accuracies(self):
        assert self.stats.ref_accuracy == pytest.approx(0.8)
        assert self.stats.var_accuracy == pytest.approx(0.7)
        assert self.stats.delta == pytest.approx(-0.1)

    def test_counts_each_flip_direction(self):
        assert self.stats.correct_to_wrong == 2
        assert self.stats.wrong_to_correct == 1

    def test_flip_rate_counts_churn_not_net_change(self):
        # 3 answers changed even though net accuracy moved by only 0.1
        assert self.stats.flip_rate == pytest.approx(0.3)

    def test_n_paired(self):
        assert self.stats.n_paired == 10


class TestFlipRateIsIndependentOfNetDelta:
    def test_zero_net_delta_can_hide_large_churn(self):
        # 4 flips each way: aggregate accuracy identical, half the answers changed.
        ref = outcomes("11110000" + "11")
        var = outcomes("00001111" + "11")
        stats_ = flip_stats(ref, var)
        assert stats_.delta == pytest.approx(0.0)
        assert stats_.flip_rate == pytest.approx(0.8)
        assert stats_.correct_to_wrong == 4
        assert stats_.wrong_to_correct == 4


class TestBootstrap:
    def test_is_deterministic_for_a_fixed_seed(self):
        ref, var = align(outcomes("1111100000"), outcomes("1111110000"))
        first = paired_bootstrap_delta_ci(ref, var, resamples=500, seed=7)
        second = paired_bootstrap_delta_ci(ref, var, resamples=500, seed=7)
        assert first == second

    def test_brackets_the_observed_delta(self):
        ref, var = align(outcomes("1" * 50 + "0" * 50), outcomes("1" * 70 + "0" * 30))
        ci = paired_bootstrap_delta_ci(ref, var, resamples=2000, seed=1)
        assert ci.low <= 0.2 <= ci.high

    def test_identical_conditions_give_ci_containing_zero(self):
        ref, var = align(outcomes("1010101010"), outcomes("1010101010"))
        ci = paired_bootstrap_delta_ci(ref, var, resamples=1000, seed=3)
        assert ci.low == 0.0 and ci.high == 0.0
        assert not ci.excludes_zero

    def test_large_separation_excludes_zero(self):
        ref, var = align(outcomes("0" * 100), outcomes("1" * 100))
        ci = paired_bootstrap_delta_ci(ref, var, resamples=1000, seed=5)
        assert ci.excludes_zero

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            paired_bootstrap_delta_ci(np.array([True]), np.array([True, False]))

    def test_rejects_empty_input(self):
        empty = np.array([], dtype=bool)
        with pytest.raises(ValueError, match="zero items"):
            paired_bootstrap_delta_ci(empty, empty)
