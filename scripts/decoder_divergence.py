#!/usr/bin/env python3
"""Measure how much the encoding of a video changes the frames a decoder returns.

CPU only, no model, no GPU. Run this first.

It isolates *one* of the two mechanisms by which encoding can change a score:
**which frames** get selected. A stable result here does not clear the encoding
of suspicion, because the second mechanism is independent — re-encoding changes
the **pixel values** of the very same frames, and compression artifacts reach the
model whether or not frame selection moved. Stage 3 is what tests that one.

    python scripts/decoder_divergence.py /path/to/videos --limit 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcc.config import FULL_GRID  # noqa: E402
from vcc.decoding import (  # noqa: E402
    AVAILABLE_BACKENDS,
    REFERENCE_FOR,
    available_backend_names,
    compare,
)
from vcc.encoding import encode, probe  # noqa: E402
from vcc.sampling import linspace_indices  # noqa: E402

VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", ".mov", ".webm")
CANDIDATE_BACKENDS = ("pyav_seek", "pyav_keyframe_only", "opencv_seek", "decord_batch")


def usable_backends() -> dict:
    """Candidate seek backends installed here, each mapped to its own reference.

    A backend that is missing is dropped from the table rather than crashing the
    run, but it is named on stdout: a narrower experiment must not be mistaken
    for a clean result.
    """
    present = set(available_backend_names())
    usable = {
        name: (AVAILABLE_BACKENDS[name], AVAILABLE_BACKENDS[REFERENCE_FOR[name]])
        for name in CANDIDATE_BACKENDS
        if name in present and REFERENCE_FOR[name] in present
    }
    absent = [name for name in CANDIDATE_BACKENDS if name not in usable]
    if absent:
        print(f"note: backend(s) unavailable and not measured: {', '.join(absent)}")
    return usable


def find_videos(root: Path, limit: int, max_seconds: float | None = None) -> list[Path]:
    """Up to `limit` videos under `root`, optionally skipping long ones.

    Cost here is dominated by full sequential decodes — three per condition, one
    per decoding library — so a single long clip can outweigh a dozen short ones.
    `max_seconds` bounds that. It is a cost control, not a sampling decision: the
    mechanism under study is GOP structure, which the encoding grid sets directly
    and which does not depend on clip length. How many clips it skipped is
    printed, so the trim is visible rather than silent.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    found = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if not found:
        raise FileNotFoundError(f"no videos under {root} (looked for {VIDEO_SUFFIXES})")
    if max_seconds is None:
        return found[:limit]

    kept, skipped = [], 0
    for path in found:
        if len(kept) == limit:
            break
        try:
            duration = probe(path, with_keyframes=False).duration_seconds
        except Exception:
            skipped += 1
            continue
        if duration > max_seconds:
            skipped += 1
            continue
        kept.append(path)
    if skipped:
        print(f"note: skipped {skipped} video(s) longer than {max_seconds:.0f}s or unreadable")
    if not kept:
        raise FileNotFoundError(f"no videos under {root} shorter than {max_seconds}s")
    return kept


def analyse(video: Path, work_dir: Path, num_frames: int, backends: dict) -> list[dict]:
    rows = []
    for condition in FULL_GRID:
        path = encode(video, condition, work_dir)
        details = probe(path)
        if details.n_frames < num_frames:
            raise ValueError(
                f"{video.name}: only {details.n_frames} frames, need {num_frames}"
            )
        indices = linspace_indices(details.n_frames, num_frames)
        row = {
            "video": video.name,
            "condition": condition.name,
            "n_keyframes": len(details.keyframe_indices),
            "mean_gop": details.mean_gop_length,
            "kbps": details.bitrate_kbps,
        }
        # Each backend against its own library's sequential decode, so that
        # colour-conversion differences cancel and only frame choice remains.
        for label, (decoder, reference_decoder) in backends.items():
            report = compare(reference_decoder(path, indices), decoder(path, indices))
            row[f"{label}_identical"] = report.frac_identical
            row[f"{label}_mad"] = report.mean_abs_diff
        rows.append(row)
    return rows


# Column headings are shortened only for display; CSV keeps the full backend name.
SHORT_NAMES = {
    "pyav_seek": "seek",
    "pyav_keyframe_only": "kf_only",
    "opencv_seek": "opencv",
    "decord_batch": "decord",
}


class RowWriter:
    """Append rows to CSV as each video finishes, and resume from what is there.

    A full sweep takes tens of minutes on a 2-vCPU machine, and a hosted runtime
    can drop at any point in it. Writing only at the end means a disconnect at
    the last video costs every video — which is exactly what happened once here,
    losing four completed videos. Rows are flushed per video instead, and videos
    already present are skipped on restart.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._writer = None
        self._handle = None

    def already_done(self) -> set[str]:
        if self.path is None or not self.path.is_file():
            return set()
        with self.path.open(newline="", encoding="utf-8") as handle:
            return {row["video"] for row in csv.DictReader(handle)}

    def __enter__(self) -> RowWriter:
        if self.path is None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._existing = self.path.is_file() and self.path.stat().st_size > 0
        self._handle = self.path.open("a", newline="", encoding="utf-8")
        return self

    def write(self, rows: list[dict]) -> None:
        if self._handle is None or not rows:
            return
        if self._writer is None:
            self._writer = csv.DictWriter(self._handle, fieldnames=list(rows[0]))
            if not self._existing:
                self._writer.writeheader()
        self._writer.writerows(rows)
        self._handle.flush()

    def __exit__(self, *exc_info) -> None:
        if self._handle is not None:
            self._handle.close()

    def read_all(self) -> list[dict]:
        """Every row on disk, numeric columns restored from their string form."""
        if self.path is None or not self.path.is_file():
            return []
        with self.path.open(newline="", encoding="utf-8") as handle:
            return [_coerce(row) for row in csv.DictReader(handle)]


def _coerce(row: dict) -> dict:
    """CSV gives back strings; the table formatter needs numbers."""
    restored = {}
    for key, value in row.items():
        if key in ("video", "condition"):
            restored[key] = value
            continue
        try:
            restored[key] = float(value)
        except (TypeError, ValueError):
            restored[key] = value
    return restored


def print_table(rows: list[dict], backends: dict) -> None:
    labels = list(backends)
    header = (
        f"{'video':<22}{'condition':<16}{'#kf':>5}{'meanGOP':>9}{'kbps':>9}"
        + "".join(f"{SHORT_NAMES.get(name, name):>9}" for name in labels)
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = "".join(f"{row[f'{name}_identical']:>9.2f}" for name in labels)
        print(
            f"{row['video'][:21]:<22}{row['condition']:<16}{int(row['n_keyframes']):>5}"
            f"{row['mean_gop']:>9.0f}{row['kbps']:>9.0f}{cells}"
        )
    print("\nBackend columns: fraction of frames identical to a sequential decode of")
    print("the same file. 1.00 means that decode path is frame-accurate and safe.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path, help="directory of source videos")
    parser.add_argument("--limit", type=int, default=10, help="max videos to analyse")
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--work-dir", type=Path, default=Path("./vcc_work/encoded"))
    parser.add_argument("--csv", type=Path, help="optional path to write results as CSV")
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="skip videos longer than this; bounds decode cost, reported when it applies",
    )
    args = parser.parse_args()

    try:
        videos = find_videos(args.video_dir, args.limit, args.max_seconds)
    except (NotADirectoryError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    backends = usable_backends()
    if not backends:
        print("error: no decode backends installed", file=sys.stderr)
        return 1

    store = RowWriter(args.csv)
    done = store.already_done()
    if done:
        print(f"resuming: {len(done)} video(s) already in {args.csv}")

    # Progress is printed per video and flushed. Without this the script was
    # silent for minutes, which is indistinguishable from a hang.
    fresh: list[dict] = []
    with store:
        for position, video in enumerate(videos, start=1):
            if video.name in done:
                print(f"[{position}/{len(videos)}] {video.name} ... cached", flush=True)
                continue
            print(f"[{position}/{len(videos)}] {video.name} ...", end="", flush=True)
            try:
                video_rows = analyse(video, args.work_dir, args.num_frames, backends)
            except Exception as exc:
                print(f" failed: {exc}", flush=True)
                continue
            store.write(video_rows)
            fresh.extend(video_rows)
            worst = min(
                (r[f"{name}_identical"] for r in video_rows for name in backends),
                default=1.0,
            )
            print(f" done ({len(video_rows)} conditions, worst={worst:.2f})", flush=True)
    print()

    # Prefer what is on disk, so a resumed run reports the cached videos too.
    rows = store.read_all() or fresh
    if not rows:
        print("error: no videos analysed successfully", file=sys.stderr)
        return 1

    print_table(rows, backends)
    if args.csv:
        print(f"\n{len(rows)} rows in {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
