"""Append-only outcome store, so a disconnected session loses at most one item.

Colab and Kaggle sessions end without warning, and a full grid run is hours of
work. Every scored (item, condition, model) triple is flushed to disk as it is
produced, and `completed()` lets a restarted run skip what already exists.

The file is JSONL rather than a pickle so that a partially-written run is still
readable, and so the record of what was actually evaluated can be published
alongside the results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .metrics import ItemOutcome
from .ranking import ModelOutcomes

CompletionKey = tuple[str, str, str]  # (item_id, condition, model)


@dataclass(frozen=True)
class OutcomeRecord:
    item_id: str
    condition: str
    model: str
    correct: bool

    @property
    def key(self) -> CompletionKey:
        return (self.item_id, self.condition, self.model)

    def to_json(self) -> str:
        return json.dumps(
            {
                "item_id": self.item_id,
                "condition": self.condition,
                "model": self.model,
                "correct": self.correct,
            }
        )

    @classmethod
    def from_dict(cls, payload: dict) -> OutcomeRecord:
        missing = {"item_id", "condition", "model", "correct"} - payload.keys()
        if missing:
            raise ValueError(f"outcome record missing {sorted(missing)}")
        return cls(
            item_id=str(payload["item_id"]),
            condition=str(payload["condition"]),
            model=str(payload["model"]),
            correct=bool(payload["correct"]),
        )


class OutcomeStore:
    """Append-only JSONL of scored outcomes, with resume support."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = None

    def __enter__(self) -> OutcomeStore:
        self._handle = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc_info) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def append(self, record: OutcomeRecord) -> None:
        """Write one outcome and flush immediately.

        Flushing per record costs little against a model forward pass and is what
        makes a killed session resumable rather than merely restartable.
        """
        if self._handle is None:
            raise RuntimeError("OutcomeStore must be used as a context manager")
        self._handle.write(record.to_json() + "\n")
        self._handle.flush()

    def read_all(self) -> tuple[OutcomeRecord, ...]:
        """Every record on disk. A truncated final line is dropped with a warning."""
        if not self.path.is_file():
            return ()
        records = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(OutcomeRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as exc:
                # Only the last line can be legitimately truncated, by a session
                # killed mid-write. Anything earlier is real corruption.
                if number == len(self.path.read_text(encoding="utf-8").splitlines()):
                    print(f"  ! dropping truncated final line in {self.path.name}")
                    continue
                raise ValueError(f"{self.path}: line {number} is corrupt: {exc}") from exc
        return tuple(records)

    def completed(self) -> set[CompletionKey]:
        """Keys already scored, for skipping on resume."""
        return {r.key for r in self.read_all()}

    def to_grid(self) -> dict[str, ModelOutcomes]:
        """Reshape into condition -> model -> outcomes, as `summarise` expects."""
        grid: dict[str, dict[str, list[ItemOutcome]]] = {}
        for record in self.read_all():
            by_model = grid.setdefault(record.condition, {})
            by_model.setdefault(record.model, []).append(
                ItemOutcome(item_id=record.item_id, correct=record.correct)
            )
        return {
            condition: {model: tuple(outcomes) for model, outcomes in by_model.items()}
            for condition, by_model in grid.items()
        }


def complete_items(
    grid: dict[str, ModelOutcomes], conditions: tuple[str, ...], models: tuple[str, ...]
) -> set[str]:
    """Item ids scored under *every* condition and model.

    Paired statistics need the same item set everywhere, so a partial run must be
    trimmed to this set before analysis rather than compared as-is.
    """
    if not conditions or not models:
        return set()
    per_cell = []
    for condition in conditions:
        for model in models:
            outcomes = grid.get(condition, {}).get(model, ())
            per_cell.append({o.item_id for o in outcomes})
    return set.intersection(*per_cell) if per_cell else set()


def trim_to_common_items(
    grid: dict[str, ModelOutcomes], item_ids: set[str]
) -> dict[str, ModelOutcomes]:
    """Restrict every cell of the grid to `item_ids`, preserving order."""
    return {
        condition: {
            model: tuple(o for o in outcomes if o.item_id in item_ids)
            for model, outcomes in by_model.items()
        }
        for condition, by_model in grid.items()
    }
