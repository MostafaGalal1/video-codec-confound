"""Encoding grid and run constants for the codec-confound pilot.

The central experimental variable is how a benchmark's video files are encoded.
Each `EncodingCondition` is one point in that grid. `SOURCE` is the untouched
file as distributed by the benchmark; every other condition is a re-encode of it.

Note on the reference condition: benchmark videos are *already* lossily encoded,
so no condition here is ground truth. `CRF18` exists to isolate the cost of the
re-encode itself, so that quality effects can be separated from re-encode
artifacts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Deterministic decoding everywhere; a sampling temperature would add variance
# that is indistinguishable from the codec effect we are trying to measure.
GENERATION_SEED = 1234
GENERATION_TEMPERATURE = 0.0

DEFAULT_NUM_FRAMES = 32

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_ALPHA = 0.05

# libx264 preset, held constant across every condition so that only the variable
# named by each condition changes. It is deliberately *not* part of the grid.
#
# `veryfast` is the default because encoding dominates wall-clock on the 2-vCPU
# machines this runs on: `medium` took ~37s per condition on a single TVBench
# clip, which makes even a 6-video sweep impractical. The preset changes the
# absolute rate-distortion tradeoff at a given CRF, but applies identically to
# every condition, so cross-condition comparisons stay valid. Report whichever
# value was used — it is an experimental parameter like any other.
X264_PRESET = os.environ.get("VCC_X264_PRESET", "veryfast")
_PRESET = ("-preset", X264_PRESET)
# Audio is stripped in every re-encode. The models under test are visual-only,
# and leaving audio in would make file-size comparisons meaningless.
_NO_AUDIO = ("-an",)


@dataclass(frozen=True)
class EncodingCondition:
    """One point in the encoding grid.

    An empty `ffmpeg_args` means passthrough: use the benchmark's original file
    untouched rather than invoking ffmpeg.
    """

    name: str
    ffmpeg_args: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("EncodingCondition.name must be non-empty")
        if not self.description:
            raise ValueError(f"condition {self.name!r} must have a description")

    @property
    def is_passthrough(self) -> bool:
        return len(self.ffmpeg_args) == 0


def _x264(*extra: str) -> tuple[str, ...]:
    return ("-c:v", "libx264", *_PRESET, *_NO_AUDIO, *extra)


SOURCE = EncodingCondition(
    name="source",
    ffmpeg_args=(),
    description="Benchmark file as distributed, no re-encode.",
)

CRF18 = EncodingCondition(
    name="crf18",
    ffmpeg_args=_x264("-crf", "18"),
    description="Near-transparent re-encode; isolates re-encode cost from quality loss.",
)

CRF23 = EncodingCondition(
    name="crf23",
    ffmpeg_args=_x264("-crf", "23"),
    description="libx264 default quality.",
)

CRF32 = EncodingCondition(
    name="crf32",
    ffmpeg_args=_x264("-crf", "32"),
    description="Visibly compressed, typical of low-bandwidth delivery.",
)

CRF40 = EncodingCondition(
    name="crf40",
    ffmpeg_args=_x264("-crf", "40"),
    description="Heavily compressed; strong blocking artifacts.",
)

# The two GOP conditions are the ones that speak directly to keyframe placement.
# `-sc_threshold 0` disables scene-change detection, so keyframes land on a fixed
# grid instead of at cuts. Quality (CRF) is held at the default so that any
# effect is attributable to keyframe placement rather than bitrate.
GOP_FIXED_LONG = EncodingCondition(
    name="gop_fixed_long",
    ffmpeg_args=_x264("-crf", "23", "-g", "250", "-keyint_min", "250", "-sc_threshold", "0"),
    description="Keyframes every 250 frames on a fixed grid, never at scene cuts.",
)

GOP_SHORT = EncodingCondition(
    name="gop_short",
    ffmpeg_args=_x264("-crf", "23", "-g", "10", "-keyint_min", "10"),
    description="Keyframes every 10 frames; dense keyframe coverage.",
)

# min(480, ih) rather than a flat 480: a plain `scale=-2:480` silently *upscales*
# any source shorter than 480p, which inflates file size and adds interpolation
# artifacts instead of measuring downscaling. The comma is escaped because ffmpeg
# treats an unescaped one as a filter separator.
RES480 = EncodingCondition(
    name="res480",
    ffmpeg_args=_x264("-crf", "23", "-vf", r"scale=-2:min(480\,ih)"),
    description="Downscaled so the short side is at most 480px; never upscales.",
)

# Ordered smallest-to-largest so a partial run still yields an interpretable sweep.
PILOT_GRID: tuple[EncodingCondition, ...] = (SOURCE, CRF23, CRF32, CRF40, GOP_FIXED_LONG)

FULL_GRID: tuple[EncodingCondition, ...] = (
    SOURCE,
    CRF18,
    CRF23,
    CRF32,
    CRF40,
    GOP_FIXED_LONG,
    GOP_SHORT,
    RES480,
)

# Deltas and flip rates are always computed against this condition.
REFERENCE_CONDITION = SOURCE.name


def grid_by_name(name: str) -> tuple[EncodingCondition, ...]:
    """Look up a named grid. Raises ValueError on an unknown name."""
    grids = {"pilot": PILOT_GRID, "full": FULL_GRID}
    if name not in grids:
        raise ValueError(f"unknown grid {name!r}; expected one of {sorted(grids)}")
    return grids[name]
