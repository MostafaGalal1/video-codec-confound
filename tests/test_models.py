"""Tests for the model wrapper's pure logic.

Loading weights needs a GPU and several gigabytes, so only the dtype tests
require torch. Prompt construction and option-letter handling are pure and run
everywhere: they decide what "correct" means for every item in the study, so a
silent change there would move every reported number.
"""

from __future__ import annotations

import pytest

from vcc.models import DEFAULT_MAX_PIXELS, MultipleChoiceQuestion, resolve_dtype

def question(n_options: int = 4, answer_index: int = 0) -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question="What happens first?",
        options=tuple(f"option {i}" for i in range(n_options)),
        answer_index=answer_index,
    )


class TestQuestionValidation:
    def test_rejects_fewer_than_two_options(self):
        with pytest.raises(ValueError, match="at least 2 options"):
            MultipleChoiceQuestion("q", ("only",), 0)

    def test_rejects_an_answer_index_past_the_end(self):
        with pytest.raises(ValueError, match="outside 0..1"):
            MultipleChoiceQuestion("q", ("a", "b"), 2)

    def test_rejects_a_negative_answer_index(self):
        with pytest.raises(ValueError, match="outside"):
            MultipleChoiceQuestion("q", ("a", "b"), -1)

    def test_accepts_the_last_valid_index(self):
        assert MultipleChoiceQuestion("q", ("a", "b"), 1).answer_index == 1


class TestLetters:
    def test_letters_start_at_a_and_are_contiguous(self):
        assert question(4).letters == ("A", "B", "C", "D")

    def test_letter_count_matches_option_count(self):
        assert len(question(2).letters) == 2

    def test_letters_extend_past_four_options(self):
        assert question(6).letters[-1] == "F"


class TestPrompt:
    def test_every_option_is_labelled_with_its_letter(self):
        text = question(3).prompt()
        assert "A. option 0" in text
        assert "B. option 1" in text
        assert "C. option 2" in text

    def test_the_question_leads(self):
        assert question().prompt().startswith("What happens first?")

    def test_the_answer_index_is_not_leaked_into_the_prompt(self):
        # The correct option must not be distinguishable from the text the model
        # sees, or accuracy would measure the prompt rather than the frames.
        first = MultipleChoiceQuestion("q", ("a", "b", "c"), 0).prompt()
        last = MultipleChoiceQuestion("q", ("a", "b", "c"), 2).prompt()
        assert first == last

    def test_instructs_the_model_to_answer_with_a_letter(self):
        assert "letter" in question().prompt().lower()


class TestPixelBudget:
    def test_budget_is_pinned_to_a_concrete_value(self):
        # Left to the checkpoint default, the same frame would become a
        # different number of tokens for different models, which is a second
        # uncontrolled variable in a study about uncontrolled variables.
        assert isinstance(DEFAULT_MAX_PIXELS, int)
        assert DEFAULT_MAX_PIXELS > 0


class TestResolveDtype:
    """These need torch; the rest of the file does not."""

    def test_cpu_uses_float32(self):
        torch = pytest.importorskip("torch")
        assert resolve_dtype("cpu") is torch.float32

    def test_gpu_defaults_to_float16(self):
        # T4 has no usable bfloat16; float16 is the correct default there.
        torch = pytest.importorskip("torch")
        assert resolve_dtype("cuda") is torch.float16

    def test_explicit_dtype_overrides_the_device_default(self):
        torch = pytest.importorskip("torch")
        assert resolve_dtype("cpu", "float16") is torch.float16

    def test_explicit_dtype_is_honoured_on_gpu(self):
        torch = pytest.importorskip("torch")
        assert resolve_dtype("cuda", "bfloat16") is torch.bfloat16
