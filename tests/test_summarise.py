"""Tests for the top-level summary that produces the reported numbers.

This is the function whose output goes into the paper, so what it does with a
borderline result matters more than anything else here: a per-cell p-value that
would pass on its own must not be reported as significant once the whole grid of
tests is accounted for.
"""

from __future__ import annotations

import pytest

from vcc.config import REFERENCE_CONDITION
from vcc.runner import summarise
from vcc.testing import outcomes


def grid(**conditions) -> dict:
    """Build a results grid from per-condition, per-model correctness patterns."""
    return {
        condition: {model: outcomes(pattern) for model, pattern in models.items()}
        for condition, models in conditions.items()
    }


class TestShape:
    def test_reports_the_family_size_and_correction(self):
        result = summarise(
            grid(source={"m": "1100"}, crf40={"m": "1000"})
        )
        assert result["n_tests_in_family"] == 1
        assert result["correction"] == "holm-bonferroni"

    def test_reference_condition_is_not_compared_against_itself(self):
        result = summarise(grid(source={"m": "1100"}, crf40={"m": "1000"}))
        assert REFERENCE_CONDITION not in result["conditions"]

    def test_every_variant_condition_appears(self):
        result = summarise(
            grid(source={"m": "1100"}, crf32={"m": "1000"}, crf40={"m": "0000"})
        )
        assert set(result["conditions"]) == {"crf32", "crf40"}

    def test_missing_reference_condition_raises(self):
        with pytest.raises(ValueError, match="reference condition"):
            summarise(grid(crf40={"m": "1000"}))


class TestCorrection:
    def test_raw_and_adjusted_p_are_both_reported(self):
        result = summarise(grid(source={"m": "1100"}, crf40={"m": "1000"}))
        cell = result["conditions"]["crf40"]["per_model"]["m"]
        assert "mcnemar_p" in cell and "mcnemar_p_holm" in cell

    def test_adjusted_p_is_never_below_raw(self):
        result = summarise(
            grid(
                source={"a": "1" * 40, "b": "1" * 40},
                crf32={"a": "0" * 20 + "1" * 20, "b": "0" * 10 + "1" * 30},
                crf40={"a": "0" * 30 + "1" * 10, "b": "0" * 15 + "1" * 25},
            )
        )
        for block in result["conditions"].values():
            for cell in block["per_model"].values():
                assert cell["mcnemar_p_holm"] >= cell["mcnemar_p"]

    def test_a_lone_borderline_result_is_not_called_significant(self):
        # Six discordant pairs all in one direction gives raw p = 2*0.5**6 =
        # 0.031, which passes on its own. Against a family of four tests Holm
        # scales it to 0.125, and it must not be reported as significant.
        result = summarise(
            grid(
                source={"a": "1" * 40, "b": "1" * 40},
                crf32={"a": "0" * 6 + "1" * 34, "b": "1" * 40},
                crf40={"a": "0" * 6 + "1" * 34, "b": "1" * 40},
            )
        )
        cell = result["conditions"]["crf32"]["per_model"]["a"]
        assert cell["mcnemar_p"] == pytest.approx(0.03125)
        assert cell["mcnemar_p_holm"] == pytest.approx(0.125)
        assert not cell["significant"]

    def test_an_overwhelming_result_still_survives_correction(self):
        result = summarise(
            grid(
                source={"a": "1" * 40, "b": "1" * 40},
                crf40={"a": "0" * 40, "b": "1" * 40},
            )
        )
        assert result["conditions"]["crf40"]["per_model"]["a"]["significant"]

    def test_significance_flag_follows_the_adjusted_value(self):
        result = summarise(
            grid(source={"a": "1" * 40}, crf40={"a": "0" * 40})
        )
        cell = result["conditions"]["crf40"]["per_model"]["a"]
        assert cell["significant"] == (cell["mcnemar_p_holm"] < 0.05)


class TestRanking:
    def test_ranking_is_absent_with_a_single_model(self):
        result = summarise(grid(source={"m": "1100"}, crf40={"m": "1000"}))
        assert result["conditions"]["crf40"]["ranking"] is None

    def test_ranking_is_present_with_two_models(self):
        result = summarise(
            grid(source={"a": "1100", "b": "1000"}, crf40={"a": "1000", "b": "1100"})
        )
        assert result["conditions"]["crf40"]["ranking"] is not None
