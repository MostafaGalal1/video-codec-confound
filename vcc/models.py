"""Video-QA model wrappers, scored by option log-likelihood rather than generation.

Scoring choice matters for this study. Free generation introduces sampling and
parsing variance that is indistinguishable from the codec effect being measured,
and the effect sizes of interest are a few percent. Comparing the log-likelihood
of each option letter is deterministic given the same frames, so any change in
the score is attributable to the frames themselves.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# MPS lacks kernels for a few ops used by vision towers; falling back to CPU for
# those is far faster than refusing to run on Apple silicon.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


@dataclass(frozen=True)
class MultipleChoiceQuestion:
    question: str
    options: tuple[str, ...]
    answer_index: int

    def __post_init__(self) -> None:
        if len(self.options) < 2:
            raise ValueError(f"need at least 2 options, got {len(self.options)}")
        if not 0 <= self.answer_index < len(self.options):
            raise ValueError(
                f"answer_index {self.answer_index} outside 0..{len(self.options) - 1}"
            )

    @property
    def letters(self) -> tuple[str, ...]:
        return tuple(chr(ord("A") + i) for i in range(len(self.options)))

    def prompt(self) -> str:
        lines = [self.question, ""]
        lines += [f"{letter}. {text}" for letter, text in zip(self.letters, self.options)]
        lines.append("")
        lines.append("Answer with the letter of the correct option.")
        return "\n".join(lines)


class VideoQAModel(Protocol):
    name: str

    def predict(self, frames: np.ndarray, question: MultipleChoiceQuestion) -> int:
        """Return the index of the chosen option."""


def select_device(preferred: str | None = None) -> str:
    """Pick the best available torch device: cuda > mps > cpu."""
    import torch

    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QwenVideoQA:
    """Qwen2.5-VL scored by the log-probability of each option letter."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str | None = None,
        dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.name = model_id
        self.device = select_device(device)
        # float32 on CPU: half precision there is slower, not faster.
        resolved = (
            torch.float32
            if self.device == "cpu"
            else (torch.float16 if dtype == "auto" else getattr(torch, dtype))
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=resolved
        ).to(self.device)
        self.model.eval()
        self._torch = torch

    def _letter_token_ids(self, letters: tuple[str, ...]) -> list[int]:
        """Token id for each option letter, as it appears after the prompt."""
        ids = []
        for letter in letters:
            encoded = self.processor.tokenizer.encode(letter, add_special_tokens=False)
            if not encoded:
                raise ValueError(f"tokenizer produced no token for option letter {letter!r}")
            ids.append(encoded[0])
        return ids

    def predict(self, frames: np.ndarray, question: MultipleChoiceQuestion) -> int:
        """Choose the option whose letter has the highest next-token log-prob."""
        torch = self._torch
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": question.prompt()},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            videos=[list(frames)],
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]

        letter_ids = self._letter_token_ids(question.letters)
        scores = torch.log_softmax(logits.float(), dim=-1)[letter_ids]
        return int(torch.argmax(scores).item())
