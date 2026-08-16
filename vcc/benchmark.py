"""Load a video-QA benchmark from a JSONL manifest.

One JSON object per line:

    {"item_id": "tvbench_0001", "video": "videos/abc.mp4",
     "question": "What happens first?", "options": ["A thing", "Another thing"],
     "answer_index": 0}

Keeping the harness manifest-driven means any benchmark can be pointed at it
without a bespoke loader, and the exact item set used for a run is a file that
can be published alongside the results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .models import MultipleChoiceQuestion

REQUIRED_FIELDS = ("item_id", "video", "question", "options", "answer_index")


@dataclass(frozen=True)
class BenchmarkItem:
    item_id: str
    video_path: Path
    question: MultipleChoiceQuestion


def _parse_line(payload: dict, root: Path, line_number: int) -> BenchmarkItem:
    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"line {line_number}: missing field(s) {missing}")
    video_path = Path(payload["video"])
    if not video_path.is_absolute():
        video_path = root / video_path
    options = tuple(payload["options"])
    if not all(isinstance(o, str) for o in options):
        raise ValueError(f"line {line_number}: options must all be strings")
    return BenchmarkItem(
        item_id=str(payload["item_id"]),
        video_path=video_path,
        question=MultipleChoiceQuestion(
            question=str(payload["question"]),
            options=options,
            answer_index=int(payload["answer_index"]),
        ),
    )


def load_manifest(path: Path, *, limit: int | None = None) -> tuple[BenchmarkItem, ...]:
    """Read and validate a manifest. Video paths resolve relative to the manifest.

    Validation is strict and fails on the first bad line: a pilot that silently
    skips malformed items would report an accuracy over an unknown item set.
    """
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    root = path.parent
    items: list[BenchmarkItem] = []
    seen: set[str] = set()

    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON ({exc.msg})") from exc
            item = _parse_line(payload, root, line_number)
            if item.item_id in seen:
                raise ValueError(f"line {line_number}: duplicate item_id {item.item_id!r}")
            seen.add(item.item_id)
            items.append(item)
            if limit is not None and len(items) >= limit:
                break

    if not items:
        raise ValueError(f"manifest {path} contained no items")
    return tuple(items)


def missing_videos(items: tuple[BenchmarkItem, ...]) -> tuple[Path, ...]:
    """Video paths referenced by the manifest that do not exist on disk."""
    return tuple(sorted({i.video_path for i in items if not i.video_path.is_file()}))
