#!/usr/bin/env python3
"""Build a JSONL manifest from an MVBench or TVBench download.

Both benchmarks ship per-task JSON annotation files alongside a tree of source
videos. This walks the annotation files, resolves each video on disk, converts
the answer string to an index, and writes one manifest the rest of the harness
can consume.

Items that cannot be converted are skipped and *counted by reason* — a partial
manifest is a valid experiment, a silently truncated one is not.

    python scripts/build_manifest.py tvbench \\
        --annotations ~/data/TVBench/json \\
        --videos      ~/data/TVBench/video \\
        --output      manifests/tvbench.jsonl

Add --per-task-limit 20 for a fast pilot subset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcc.converters import (  # noqa: E402
    MVBENCH_TASKS,
    TVBENCH_TASKS,
    convert_dataset,
)

TASK_SETS = {"mvbench": MVBENCH_TASKS, "tvbench": TVBENCH_TASKS}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=sorted(TASK_SETS))
    parser.add_argument(
        "--annotations", type=Path, required=True, help="directory of <task>.json files"
    )
    parser.add_argument(
        "--videos", type=Path, required=True, help="root of the video tree"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--per-task-limit",
        type=int,
        default=None,
        help="cap items per task; use for a pilot subset",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="restrict to these task names (default: all for the dataset)",
    )
    parser.add_argument(
        "--min-written",
        type=int,
        default=1,
        help="fail if fewer than this many items convert (default 1)",
    )
    args = parser.parse_args()

    known = TASK_SETS[args.dataset]
    tasks = tuple(args.tasks) if args.tasks else known
    if args.tasks:
        unknown = [t for t in tasks if t not in known]
        if unknown:
            print(
                f"error: not {args.dataset} tasks: {unknown}\n"
                f"known tasks: {', '.join(known)}",
                file=sys.stderr,
            )
            return 2

    if not args.annotations.is_dir():
        print(f"error: annotations directory not found: {args.annotations}", file=sys.stderr)
        return 1

    try:
        report = convert_dataset(
            args.annotations,
            args.videos,
            args.output,
            tasks=tasks,
            per_task_limit=args.per_task_limit,
        )
    except NotADirectoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(report.describe())
    print(f"\nmanifest: {args.output}")

    if report.written < args.min_written:
        print(
            f"\nerror: only {report.written} items converted (--min-written "
            f"{args.min_written}). Check that --videos points at the extracted "
            "video tree and that the source videos were downloaded.",
            file=sys.stderr,
        )
        return 1

    if report.skipped:
        share = len(report.skipped) / (len(report.skipped) + report.written)
        print(f"\nnote: {share:.1%} of annotations were skipped; reasons above.")
        print("Report this share in the paper — it defines the evaluated item set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
