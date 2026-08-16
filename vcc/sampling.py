"""Index conventions for "uniformly sample N frames".

That phrase appears in nearly every video-LLM paper and does not name a unique
operation. The conventions below all appear in released evaluation code and
return different frames from the same video, so a protocol reported only as
"32 uniformly sampled frames" is not reproducible from the paper text.

Everything here is pure integer arithmetic: no decoding, no dependencies beyond
numpy, and cheap to check against a real implementation.
"""

from __future__ import annotations

import numpy as np


def _validate(total_frames: int, num_frames: int) -> None:
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")


def linspace_indices(total_frames: int, num_frames: int) -> tuple[int, ...]:
    """Endpoints included: np.linspace(0, total-1, n), rounded.

    Always samples the first and last frame.
    """
    _validate(total_frames, num_frames)
    raw = np.linspace(0, total_frames - 1, num_frames)
    return tuple(int(i) for i in np.round(raw).astype(int))


def segment_center_indices(total_frames: int, num_frames: int) -> tuple[int, ...]:
    """Split the video into N equal segments and take each segment's centre.

    Never samples the first or last frame, which matters for questions whose
    evidence sits at a boundary.
    """
    _validate(total_frames, num_frames)
    edges = np.linspace(0, total_frames, num_frames + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    return tuple(int(min(total_frames - 1, int(c))) for c in centers)


def stride_indices(total_frames: int, num_frames: int) -> tuple[int, ...]:
    """Fixed integer stride from frame 0: arange(0, total, total // n).

    Truncating the stride biases sampling toward the start of the video; the
    tail is dropped whenever total is not a multiple of n.
    """
    _validate(total_frames, num_frames)
    stride = max(1, total_frames // num_frames)
    return tuple(int(i) for i in np.arange(0, total_frames, stride)[:num_frames])


def fps_indices(total_frames: int, source_fps: float, target_fps: float) -> tuple[int, ...]:
    """Sample at a fixed target frame rate rather than a fixed frame count.

    Yields a variable number of frames, which is why methods that cap the token
    budget cannot use it directly without truncation.
    """
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError(f"fps values must be positive, got {source_fps} and {target_fps}")
    _validate(total_frames, 1)
    step = source_fps / target_fps
    return tuple(int(i) for i in np.arange(0, total_frames, step).astype(int))


CONVENTIONS = {
    "linspace": linspace_indices,
    "segment_center": segment_center_indices,
    "stride": stride_indices,
}


def overlap(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    """Jaccard overlap between two index sets, in [0, 1]."""
    set_a, set_b = set(first), set(second)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def snap_to_keyframes(
    indices: tuple[int, ...], keyframes: tuple[int, ...]
) -> tuple[int, ...]:
    """Map requested indices to the preceding keyframe.

    This models a decoder that seeks to a keyframe and does not decode forward —
    a common speed optimisation. The resulting frames depend entirely on the
    file's GOP structure, so the same request against two encodings of the same
    video returns different pixels.
    """
    if not keyframes:
        raise ValueError("cannot snap to an empty keyframe list")
    ordered = sorted(keyframes)
    snapped = []
    for index in indices:
        candidates = [k for k in ordered if k <= index]
        snapped.append(candidates[-1] if candidates else ordered[0])
    return tuple(snapped)
