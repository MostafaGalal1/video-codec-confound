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

# Cap on visual tokens per frame. Qwen's processors accept a pixel budget; at 32
# frames an uncapped 720p clip can exhaust a 16GB GPU, and — more importantly for
# this study — the budget is what decides how many tokens each frame becomes. It
# is pinned rather than left to the checkpoint's default so that the same frame
# yields the same token count for every model and every condition.
DEFAULT_MAX_PIXELS = 360 * 420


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


def resolve_dtype(device: str, dtype: str = "auto"):
    """Torch dtype for a device. float32 on CPU: half precision there is slower."""
    import torch

    if dtype != "auto":
        return getattr(torch, dtype)
    return torch.float32 if device == "cpu" else torch.float16


def _auto_vlm_class():
    """The transformers auto-class that resolves a VLM checkpoint from its config.

    Deliberately not a hard-coded architecture. The grid compares Qwen2.5-VL
    against Qwen2-VL, which are different classes, and naming one of them here
    means the second model fails to load *after* the first has already been
    scored — the most expensive possible moment to discover it. The auto-class
    was renamed across transformers releases, so both names are tried.
    """
    import transformers

    for attribute in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        cls = getattr(transformers, attribute, None)
        if cls is not None:
            return cls
    raise ImportError(
        "transformers exposes neither AutoModelForImageTextToText nor "
        "AutoModelForVision2Seq; upgrade transformers"
    )


def _load_model(model_id: str, dtype):
    """Load a VLM checkpoint, tolerating the dtype keyword rename."""
    auto_class = _auto_vlm_class()
    try:
        return auto_class.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        return auto_class.from_pretrained(model_id, torch_dtype=dtype)


class QwenVideoQA:
    """A Qwen-family video LLM scored by the log-probability of each option letter."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str | None = None,
        dtype: str = "auto",
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        import torch

        from transformers import AutoProcessor

        self.name = model_id
        self.device = select_device(device)
        self.processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)
        self.model = _load_model(model_id, resolve_dtype(self.device, dtype))
        self.model.to(self.device)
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
