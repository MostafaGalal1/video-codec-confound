"""Decode specific frame indices through several backends, and measure disagreement.

`decode_sequential` is the reference: it walks every frame in order and keeps the
requested ones, so it returns exactly the frames asked for. The seek-based
backends are what evaluation code actually uses, because sequential decoding of a
long video is slow. Whether they return the same pixels is an empirical question,
which is what `compare` answers.

Backends are imported lazily so that the pure parts of this package stay usable
without PyAV or OpenCV installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class BackendUnavailable(RuntimeError):
    """A decoding backend is not installed."""


@dataclass(frozen=True)
class DecodedFrames:
    backend: str
    requested: tuple[int, ...]
    frames: np.ndarray  # (N, H, W, 3) uint8, RGB

    def __post_init__(self) -> None:
        if self.frames.shape[0] != len(self.requested):
            raise ValueError(
                f"{self.backend}: got {self.frames.shape[0]} frames "
                f"for {len(self.requested)} requested indices"
            )


@dataclass(frozen=True)
class DivergenceReport:
    backend_a: str
    backend_b: str
    n_frames: int
    n_identical: int
    mean_abs_diff: float
    max_abs_diff: float

    @property
    def frac_identical(self) -> float:
        return self.n_identical / self.n_frames if self.n_frames else 1.0

    @property
    def agrees(self) -> bool:
        return self.n_identical == self.n_frames


def decode_sequential(path: Path, indices: tuple[int, ...]) -> DecodedFrames:
    """Reference decode: walk the stream in order and keep the requested indices.

    Correct by construction, and the slowest option.
    """
    av = _import_av()
    wanted = set(indices)
    collected: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for position, frame in enumerate(container.decode(stream)):
            if position in wanted:
                collected[position] = frame.to_ndarray(format="rgb24")
            if len(collected) == len(wanted):
                break
    missing = wanted - collected.keys()
    if missing:
        raise ValueError(f"{path.name}: could not decode frames {sorted(missing)[:5]}")
    return DecodedFrames("sequential", indices, np.stack([collected[i] for i in indices]))


def _frame_position(frame, time_base, rate, start_time: int) -> int:
    """Recover a frame's index from its presentation timestamp."""
    pts = 0 if frame.pts is None else frame.pts - start_time
    return int(round(float(pts * time_base) * float(rate)))


def decode_pyav_seek(path: Path, indices: tuple[int, ...]) -> DecodedFrames:
    """Correct fast path: seek to the preceding keyframe, then decode forward.

    This is what a careful implementation does, and it should agree with
    `decode_sequential` on every frame. It is included as a control: if it
    disagrees, the disagreement is a decoder bug rather than a protocol choice.
    """
    av = _import_av()
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base, rate = stream.time_base, stream.average_rate
        start_time = stream.start_time or 0
        for index in indices:
            timestamp = start_time + int(index / float(rate) / float(time_base))
            container.seek(timestamp, stream=stream, backward=True, any_frame=False)
            chosen = None
            for frame in container.decode(stream):
                if _frame_position(frame, time_base, rate, start_time) >= index:
                    chosen = frame
                    break
            if chosen is None:
                raise ValueError(f"{path.name}: could not reach frame {index} after seek")
            frames.append(chosen.to_ndarray(format="rgb24"))
    return DecodedFrames("pyav_seek", indices, np.stack(frames))


def decode_pyav_keyframe_only(path: Path, indices: tuple[int, ...]) -> DecodedFrames:
    """Seek and take the first frame available, without decoding forward.

    Deliberately *not* frame-accurate. This is the naive fast pattern — seek,
    grab, move on — and what it returns is decided by the file's GOP structure
    rather than by the requested indices. Measured here so that the size of that
    effect is a number rather than an assumption.
    """
    av = _import_av()
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base, rate = stream.time_base, stream.average_rate
        start_time = stream.start_time or 0
        for index in indices:
            timestamp = start_time + int(index / float(rate) / float(time_base))
            container.seek(timestamp, stream=stream, backward=True, any_frame=False)
            decoded = next(container.decode(stream), None)
            if decoded is None:
                raise ValueError(f"{path.name}: seek to frame {index} returned nothing")
            frames.append(decoded.to_ndarray(format="rgb24"))
    return DecodedFrames("pyav_keyframe_only", indices, np.stack(frames))


def decode_opencv_seek(path: Path, indices: tuple[int, ...]) -> DecodedFrames:
    """Seek with cv2.CAP_PROP_POS_FRAMES, the most common one-liner in eval code.

    OpenCV's frame-position seek is not guaranteed to be frame-accurate for all
    codecs and containers, which is precisely why it is measured here rather
    than trusted.
    """
    cv2 = _import_cv2()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open {path}")
    try:
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{path.name}: OpenCV failed to read frame {index}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return DecodedFrames("opencv_seek", indices, np.stack(frames))


def compare(first: DecodedFrames, second: DecodedFrames) -> DivergenceReport:
    """Pixel-level comparison of two decodes of the same requested indices."""
    if first.requested != second.requested:
        raise ValueError("cannot compare decodes of different requested indices")
    if first.frames.shape != second.frames.shape:
        raise ValueError(
            f"frame shape mismatch: {first.frames.shape} vs {second.frames.shape}"
        )
    a = first.frames.astype(np.int16)
    b = second.frames.astype(np.int16)
    per_frame = np.abs(a - b).reshape(a.shape[0], -1)
    return DivergenceReport(
        backend_a=first.backend,
        backend_b=second.backend,
        n_frames=a.shape[0],
        n_identical=int((per_frame.max(axis=1) == 0).sum()),
        mean_abs_diff=float(per_frame.mean()),
        max_abs_diff=float(per_frame.max()) if per_frame.size else 0.0,
    )


def _import_av():
    try:
        import av
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BackendUnavailable("PyAV not installed; pip install av") from exc
    return av


def _import_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BackendUnavailable(
            "OpenCV not installed; pip install opencv-python-headless"
        ) from exc
    return cv2


AVAILABLE_BACKENDS = {
    "sequential": decode_sequential,
    "pyav_seek": decode_pyav_seek,
    "pyav_keyframe_only": decode_pyav_keyframe_only,
    "opencv_seek": decode_opencv_seek,
}
