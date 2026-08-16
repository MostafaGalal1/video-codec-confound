"""Re-encode benchmark videos across the grid, and probe what changed.

`probe` reports keyframe positions as well as the usual bitrate and dimensions.
Keyframe placement is the variable the GOP conditions manipulate, and it is also
what determines which frames a keyframe-seeking decoder can actually return, so
it is recorded for every condition rather than inferred.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import EncodingCondition

FFMPEG_TIMEOUT_SECONDS = 900


class FFmpegError(RuntimeError):
    """ffmpeg or ffprobe exited non-zero."""


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    duration_seconds: float
    n_frames: int
    width: int
    height: int
    size_bytes: int
    keyframe_indices: tuple[int, ...]

    @property
    def bitrate_kbps(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return (self.size_bytes * 8) / self.duration_seconds / 1000

    @property
    def mean_gop_length(self) -> float:
        """Average spacing between keyframes, in frames.

        This is the concrete form of "how often does the whole picture get
        re-sent" — large values mean long runs carried entirely by deltas.
        """
        if len(self.keyframe_indices) < 2:
            return float(self.n_frames)
        spans = [
            b - a for a, b in zip(self.keyframe_indices, self.keyframe_indices[1:])
        ]
        return sum(spans) / len(spans)


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FFmpegError(
            f"{name} not found on PATH. Install ffmpeg "
            "(macOS: brew install ffmpeg; Colab/Kaggle: apt-get install -y ffmpeg)."
        )
    return path


def _run(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"timed out after {FFMPEG_TIMEOUT_SECONDS}s: {' '.join(command[:6])}") from exc
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise FFmpegError(f"command failed ({result.returncode}): {' '.join(command[:6])}\n{tail}")
    return result.stdout


def encode(
    source: Path,
    condition: EncodingCondition,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Produce the re-encoded file for `condition`, returning its path.

    Passthrough conditions return the source path untouched — copying would risk
    silently normalising the container and defeat the purpose of the condition.
    Existing outputs are reused unless `overwrite` is set, so a run can resume.
    """
    if not source.is_file():
        raise FileNotFoundError(f"source video not found: {source}")
    if condition.is_passthrough:
        return source

    destination = output_dir / condition.name / f"{source.stem}.mp4"
    if destination.exists() and not overwrite:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        _require_tool("ffmpeg"),
        "-y",
        "-i", str(source),
        *condition.ffmpeg_args,
        str(destination),
    ]
    _run(command)
    if not destination.exists() or destination.stat().st_size == 0:
        raise FFmpegError(f"ffmpeg produced no output for {source.name} @ {condition.name}")
    return destination


def scan_frames(path: Path) -> tuple[int, tuple[int, ...]]:
    """Total frame count and keyframe indices, from a single ffprobe pass.

    Reading both from one pass matters: this walks the whole stream, and doing
    it twice (once to count, once to find keyframes) doubled the cost of every
    condition in the grid.
    """
    command = [
        _require_tool("ffprobe"),
        "-loglevel", "error",
        "-select_streams", "v:0",
        "-show_entries", "frame=key_frame",
        "-of", "json",
        str(path),
    ]
    frames = json.loads(_run(command)).get("frames", [])
    keyframes = tuple(i for i, frame in enumerate(frames) if frame.get("key_frame") == 1)
    return len(frames), keyframes


def keyframe_indices(path: Path) -> tuple[int, ...]:
    """Frame indices of every keyframe, in decode order."""
    return scan_frames(path)[1]


def _header(path: Path) -> dict:
    """Stream and container metadata, without decoding anything."""
    command = [
        _require_tool("ffprobe"),
        "-loglevel", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,width,height,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    return json.loads(_run(command))


def _count_frames_by_decoding(path: Path) -> int:
    """Exact frame count via full decode. Used only when the header lacks one."""
    command = [
        _require_tool("ffprobe"),
        "-loglevel", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-of", "json",
        str(path),
    ]
    stream = (json.loads(_run(command)).get("streams") or [{}])[0]
    return int(stream.get("nb_read_frames") or 0)


def probe(path: Path, *, with_keyframes: bool = True) -> VideoProbe:
    """Read stream properties.

    The frame count comes from the container header when it carries one, which
    costs no decoding. Only files without `nb_frames` fall back to a counting
    pass. When keyframes are requested the single `scan_frames` pass supplies
    both, so the file is never walked more than once.
    """
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    payload = _header(path)
    stream = (payload.get("streams") or [{}])[0]
    duration = float(
        stream.get("duration") or payload.get("format", {}).get("duration") or 0.0
    )

    if with_keyframes:
        n_frames, keyframes = scan_frames(path)
    else:
        keyframes = ()
        n_frames = int(stream.get("nb_frames") or 0) or _count_frames_by_decoding(path)

    return VideoProbe(
        path=path,
        duration_seconds=duration,
        n_frames=n_frames,
        width=int(stream.get("width") or 0),
        height=int(stream.get("height") or 0),
        size_bytes=path.stat().st_size,
        keyframe_indices=keyframes,
    )
