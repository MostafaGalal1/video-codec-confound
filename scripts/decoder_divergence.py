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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcc.config import FULL_GRID  # noqa: E402
from vcc.decoding import (  # noqa: E402
    compare,
    decode_opencv_seek,
    decode_pyav_keyframe_only,
    decode_pyav_seek,
    decode_sequential,
)
from vcc.encoding import encode, probe  # noqa: E402
from vcc.sampling import linspace_indices  # noqa: E402

VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", ".mov", ".webm")
SEEK_BACKENDS = {
    "pyav_seek": decode_pyav_seek,
    "pyav_keyframe_only": decode_pyav_keyframe_only,
    "opencv_seek": decode_opencv_seek,
}


def find_videos(root: Path, limit: int) -> list[Path]:
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    found = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if not found:
        raise FileNotFoundError(f"no videos under {root} (looked for {VIDEO_SUFFIXES})")
    return found[:limit]


def analyse(video: Path, work_dir: Path, num_frames: int) -> list[dict]:
    rows = []
    for condition in FULL_GRID:
        path = encode(video, condition, work_dir)
        details = probe(path)
        if details.n_frames < num_frames:
            raise ValueError(
                f"{video.name}: only {details.n_frames} frames, need {num_frames}"
            )
        indices = linspace_indices(details.n_frames, num_frames)
        reference = decode_sequential(path, indices)
        row = {
            "video": video.name,
            "condition": condition.name,
            "n_keyframes": len(details.keyframe_indices),
            "mean_gop": details.mean_gop_length,
            "kbps": details.bitrate_kbps,
        }
        for label, decoder in SEEK_BACKENDS.items():
            report = compare(reference, decoder(path, indices))
            row[f"{label}_identical"] = report.frac_identical
            row[f"{label}_mad"] = report.mean_abs_diff
        rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'video':<22}{'condition':<16}{'#kf':>5}{'meanGOP':>9}{'kbps':>9}"
        f"{'seek':>9}{'kf_only':>9}{'opencv':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['video'][:21]:<22}{row['condition']:<16}{row['n_keyframes']:>5}"
            f"{row['mean_gop']:>9.0f}{row['kbps']:>9.0f}"
            f"{row['pyav_seek_identical']:>9.2f}"
            f"{row['pyav_keyframe_only_identical']:>9.2f}"
            f"{row['opencv_seek_identical']:>9.2f}"
        )
    print("\nColumns seek/kf_only/opencv: fraction of frames identical to a")
    print("sequential decode of the same file. 1.00 means the decode path is safe.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path, help="directory of source videos")
    parser.add_argument("--limit", type=int, default=10, help="max videos to analyse")
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--work-dir", type=Path, default=Path("./vcc_work/encoded"))
    parser.add_argument("--csv", type=Path, help="optional path to write results as CSV")
    args = parser.parse_args()

    try:
        videos = find_videos(args.video_dir, args.limit)
    except (NotADirectoryError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Progress is printed per video and flushed. Without this the script was
    # silent for minutes, which is indistinguishable from a hang.
    rows: list[dict] = []
    for position, video in enumerate(videos, start=1):
        print(f"[{position}/{len(videos)}] {video.name} ...", end="", flush=True)
        try:
            video_rows = analyse(video, args.work_dir, args.num_frames)
        except Exception as exc:
            print(f" failed: {exc}", flush=True)
            continue
        rows.extend(video_rows)
        worst = min(r["pyav_keyframe_only_identical"] for r in video_rows)
        print(f" done ({len(video_rows)} conditions, worst kf_only={worst:.2f})", flush=True)
    print()

    if not rows:
        print("error: no videos analysed successfully", file=sys.stderr)
        return 1

    print_table(rows)
    if args.csv:
        import csv

        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {len(rows)} rows to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
