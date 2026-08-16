"""Convert MVBench and TVBench annotations into the JSONL manifest format.

Both benchmarks share a schema — `video`, `question`, `candidates`, `answer` —
and both give the answer as a *string* rather than an index. Recovering that
index is the one step that can silently corrupt every downstream number, so
`resolve_answer_index` refuses to guess: an answer that matches no candidate, or
more than one, raises rather than defaulting to zero.

Video paths are resolved by indexing the video root rather than by a hardcoded
task-to-folder mapping. The two benchmarks draw from many source datasets with
differing layouts, and an index built from what is actually on disk cannot drift
out of date the way a baked-in mapping would.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", ".mov", ".webm")

# TVBench is a re-annotated subset of the same source videos as MVBench, so the
# task lists overlap but are not identical.
MVBENCH_TASKS = (
    "action_antonym", "action_count", "action_localization", "action_prediction",
    "action_sequence", "character_order", "counterfactual_inference",
    "egocentric_navigation", "episodic_reasoning", "fine_grained_action",
    "fine_grained_pose", "moving_attribute", "moving_count", "moving_direction",
    "object_existence", "object_interaction", "object_shuffle", "scene_transition",
    "state_change", "unexpected_action",
)

TVBENCH_TASKS = (
    "action_antonym", "action_count", "action_localization", "action_sequence",
    "egocentric_sequence", "moving_direction", "object_count", "object_shuffle",
    "scene_transition", "unexpected_action",
)


class AnswerResolutionError(ValueError):
    """The answer string could not be matched to exactly one candidate."""


@dataclass(frozen=True)
class SkippedItem:
    task: str
    video: str
    reason: str


@dataclass(frozen=True)
class ConversionReport:
    written: int
    skipped: tuple[SkippedItem, ...]

    @property
    def skip_reasons(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for item in self.skipped:
            counts[item.reason] += 1
        return dict(counts)

    def describe(self) -> str:
        lines = [f"wrote {self.written} items; skipped {len(self.skipped)}"]
        for reason, count in sorted(self.skip_reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {count:>6}  {reason}")
        return "\n".join(lines)


def _normalise(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def resolve_answer_index(candidates: tuple[str, ...], answer: str) -> int:
    """Index of `answer` within `candidates`.

    Tries exact match first, then whitespace- and case-insensitive match. Raises
    if zero or more than one candidate matches; a duplicated candidate makes the
    item genuinely ambiguous and it must not be scored.
    """
    if not candidates:
        raise AnswerResolutionError("item has no candidates")
    exact = [i for i, c in enumerate(candidates) if c == answer]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise AnswerResolutionError(f"answer {answer!r} matches {len(exact)} candidates")
    loose = [i for i, c in enumerate(candidates) if _normalise(c) == _normalise(answer)]
    if len(loose) == 1:
        return loose[0]
    if len(loose) > 1:
        raise AnswerResolutionError(
            f"answer {answer!r} loosely matches {len(loose)} candidates"
        )
    raise AnswerResolutionError(f"answer {answer!r} matches no candidate")


def build_video_index(video_root: Path) -> dict[str, list[Path]]:
    """Map every video filename under `video_root` to the paths carrying it.

    Basenames repeat across source datasets, so the value is a list and callers
    must decide what an ambiguous basename means.
    """
    if not video_root.is_dir():
        raise NotADirectoryError(f"video root is not a directory: {video_root}")
    index: dict[str, list[Path]] = defaultdict(list)
    for path in video_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            index[path.name].append(path)
    return dict(index)


def _resolve_video(
    name: str, task: str, index: dict[str, list[Path]], video_root: Path
) -> Path:
    """Locate one annotation's video, preferring a path containing the task name."""
    direct = video_root / task / name
    if direct.is_file():
        return direct
    matches = index.get(name, [])
    if not matches:
        raise FileNotFoundError("video file not found under video root")
    if len(matches) > 1:
        task_scoped = [p for p in matches if task in p.parts]
        if len(task_scoped) == 1:
            return task_scoped[0]
        raise FileNotFoundError(f"basename is ambiguous across {len(matches)} paths")
    return matches[0]


def _load_annotations(path: Path) -> list[dict]:
    """Read a task file. Accepts a JSON array or one object per line."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.lstrip().startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"{path.name}: expected a JSON array")
        return payload
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def convert_task(
    annotations: list[dict],
    task: str,
    index: dict[str, list[Path]],
    video_root: Path,
) -> tuple[list[dict], list[SkippedItem]]:
    """Convert one task's annotations into manifest rows plus a skip list."""
    rows: list[dict] = []
    skipped: list[SkippedItem] = []
    for position, record in enumerate(annotations):
        video_name = str(record.get("video", ""))
        try:
            candidates = tuple(str(c) for c in record["candidates"])
            answer_index = resolve_answer_index(candidates, str(record["answer"]))
            video_path = _resolve_video(video_name, task, index, video_root)
        except KeyError as exc:
            skipped.append(SkippedItem(task, video_name, f"missing field {exc}"))
            continue
        except (AnswerResolutionError, FileNotFoundError) as exc:
            skipped.append(SkippedItem(task, video_name, str(exc)))
            continue
        rows.append(
            {
                "item_id": f"{task}_{position:05d}",
                "video": str(video_path.resolve()),
                "question": str(record["question"]),
                "options": list(candidates),
                "answer_index": answer_index,
                "task": task,
            }
        )
    return rows, skipped


def convert_dataset(
    annotation_dir: Path,
    video_root: Path,
    output: Path,
    *,
    tasks: tuple[str, ...],
    per_task_limit: int | None = None,
) -> ConversionReport:
    """Convert every task file found in `annotation_dir` into one JSONL manifest.

    Missing task files are recorded as skips rather than raised: neither
    benchmark ships every source video, and a partial manifest is still a valid
    experiment provided the omissions are reported.
    """
    index = build_video_index(video_root)
    all_rows: list[dict] = []
    all_skipped: list[SkippedItem] = []

    for task in tasks:
        task_file = annotation_dir / f"{task}.json"
        if not task_file.is_file():
            all_skipped.append(SkippedItem(task, "", "task annotation file absent"))
            continue
        annotations = _load_annotations(task_file)
        if per_task_limit is not None:
            annotations = annotations[:per_task_limit]
        rows, skipped = convert_task(annotations, task, index, video_root)
        all_rows.extend(rows)
        all_skipped.extend(skipped)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row) + "\n")

    return ConversionReport(written=len(all_rows), skipped=tuple(all_skipped))
