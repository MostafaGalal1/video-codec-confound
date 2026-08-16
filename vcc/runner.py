"""Run the encoding grid end to end and report paired statistics.

Order of operations per item and condition: re-encode the video, choose frame
indices, decode them through the configured backend, score the question. Only
the encoding changes between conditions; frame count, index convention, decoder
backend, model and prompt are all held fixed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .benchmark import BenchmarkItem, missing_videos
from .config import (
    BOOTSTRAP_ALPHA,
    DEFAULT_NUM_FRAMES,
    REFERENCE_CONDITION,
    EncodingCondition,
)
from .decoding import AVAILABLE_BACKENDS
from .encoding import encode, probe
from .metrics import ItemOutcome, flip_stats
from .models import VideoQAModel
from .multiplicity import holm_adjusted
from .ranking import ModelOutcomes, ranking_comparison
from .sampling import CONVENTIONS
from .store import OutcomeRecord, OutcomeStore


@dataclass(frozen=True)
class RunConfig:
    work_dir: Path
    num_frames: int = DEFAULT_NUM_FRAMES
    convention: str = "linspace"
    backend: str = "pyav_seek"

    def __post_init__(self) -> None:
        if self.convention not in CONVENTIONS:
            raise ValueError(
                f"unknown convention {self.convention!r}; expected one of {sorted(CONVENTIONS)}"
            )
        if self.backend not in AVAILABLE_BACKENDS:
            raise ValueError(
                f"unknown backend {self.backend!r}; expected one of {sorted(AVAILABLE_BACKENDS)}"
            )
        if self.num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {self.num_frames}")


def evaluate_item(
    model: VideoQAModel,
    item: BenchmarkItem,
    condition: EncodingCondition,
    config: RunConfig,
) -> ItemOutcome:
    """Encode, sample, decode and score a single item under one condition."""
    video_path = encode(item.video_path, condition, config.work_dir / "encoded")
    total = probe(video_path, with_keyframes=False).n_frames
    if total <= 0:
        raise ValueError(f"{video_path.name}: probe reported zero frames")
    indices = CONVENTIONS[config.convention](total, config.num_frames)
    frames = AVAILABLE_BACKENDS[config.backend](video_path, indices).frames
    predicted = model.predict(frames, item.question)
    return ItemOutcome(
        item_id=item.item_id,
        correct=predicted == item.question.answer_index,
    )


def run_condition(
    model: VideoQAModel,
    items: tuple[BenchmarkItem, ...],
    condition: EncodingCondition,
    config: RunConfig,
    *,
    on_error: str = "raise",
) -> tuple[ItemOutcome, ...]:
    """Evaluate every item under one condition.

    `on_error='skip'` drops failing items, which breaks the pairing that every
    downstream statistic depends on. It exists for exploratory runs only; the
    default raises so a broken item cannot silently shrink the item set.
    """
    if on_error not in {"raise", "skip"}:
        raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
    outcomes = []
    for item in items:
        try:
            outcomes.append(evaluate_item(model, item, condition, config))
        except Exception as exc:
            if on_error == "raise":
                raise RuntimeError(
                    f"{item.item_id} failed under condition {condition.name}: {exc}"
                ) from exc
            print(f"  ! skipped {item.item_id} ({condition.name}): {exc}")
    return tuple(outcomes)


def run_grid(
    models: dict[str, VideoQAModel],
    items: tuple[BenchmarkItem, ...],
    grid: tuple[EncodingCondition, ...],
    config: RunConfig,
) -> dict[str, ModelOutcomes]:
    """Evaluate every model under every condition. Returns condition -> model -> outcomes."""
    absent = missing_videos(items)
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} referenced video(s) missing, e.g. {[str(p) for p in absent[:3]]}"
        )
    results: dict[str, ModelOutcomes] = {}
    for condition in grid:
        print(f"[condition] {condition.name}: {condition.description}")
        results[condition.name] = {
            name: run_condition(model, items, condition, config)
            for name, model in models.items()
        }
    return results


def _prepare_frames(item: BenchmarkItem, condition: EncodingCondition, config: RunConfig):
    """Encode, sample and decode one item under one condition."""
    video_path = encode(item.video_path, condition, config.work_dir / "encoded")
    total = probe(video_path, with_keyframes=False).n_frames
    if total <= 0:
        raise ValueError(f"{video_path.name}: probe reported zero frames")
    indices = CONVENTIONS[config.convention](total, config.num_frames)
    return AVAILABLE_BACKENDS[config.backend](video_path, indices).frames


def _cleanup_encodings(
    item: BenchmarkItem, grid: tuple[EncodingCondition, ...], config: RunConfig
) -> None:
    """Delete this item's re-encoded copies. Never touches the source video."""
    for condition in grid:
        if condition.is_passthrough:
            continue
        path = config.work_dir / "encoded" / condition.name / f"{item.video_path.stem}.mp4"
        if path.is_file() and path != item.video_path:
            path.unlink()


def estimate_peak_disk_bytes(
    items: tuple[BenchmarkItem, ...],
    grid: tuple[EncodingCondition, ...],
    *,
    cleanup: bool = True,
) -> int:
    """Rough peak size of the re-encode working set, in bytes.

    With `cleanup`, only one item's re-encodes exist at a time, so the worst case
    is the largest source video across the grid. Without it every re-encode is
    retained, so the whole corpus is on disk at once — much larger, and the price
    of letting several models read byte-identical files (see `run_streaming`).

    Each re-encode is treated as no larger than its source, which holds for every
    condition in the grid except a near-lossless re-encode of an already
    compressed file.
    """
    present = [i.video_path.stat().st_size for i in items if i.video_path.is_file()]
    if not present:
        return 0
    re_encoded = sum(1 for c in grid if not c.is_passthrough)
    largest_or_total = max(present) if cleanup else sum(present)
    return largest_or_total * re_encoded


def run_streaming(
    models: dict[str, VideoQAModel],
    items: tuple[BenchmarkItem, ...],
    grid: tuple[EncodingCondition, ...],
    config: RunConfig,
    store: OutcomeStore,
    *,
    cleanup: bool = True,
    on_error: str = "skip",
    progress_every: int = 10,
) -> None:
    """Score the grid item by item, flushing results and reclaiming disk as it goes.

    Ordered item-major rather than condition-major so that peak disk is one video
    across the grid instead of the whole corpus re-encoded N times. Frames are
    decoded once per (item, condition) and shared across every model in `models`.

    `cleanup` trades disk against the strength of the pairing *between* models.
    Models passed together here share one decode, so they see identical pixels
    regardless. Models run in separate calls — the usual way to fit large models
    on one GPU — do not: with cleanup the first call deletes the re-encodes and
    the second regenerates them, so cross-model comparisons rest on ffmpeg being
    bit-reproducible. With `cleanup=False` the files survive and `encode` returns
    the existing path untouched, so the later model reads the very same bytes.
    Prefer `cleanup=False` whenever the corpus fits on disk; reserve cleanup for
    runs too large to retain, and then report models separately rather than
    ranking them against each other.

    Safe to re-run: outcomes already in `store` are skipped, so a session that
    dies mid-run resumes from where it stopped.
    """
    if on_error not in {"raise", "skip"}:
        raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
    completed = store.completed()
    if completed:
        print(f"resuming: {len(completed)} outcomes already recorded")

    failures = 0
    for position, item in enumerate(items, start=1):
        for condition in grid:
            pending = [
                name
                for name in models
                if (item.item_id, condition.name, name) not in completed
            ]
            if not pending:
                continue
            try:
                frames = _prepare_frames(item, condition, config)
                for name in pending:
                    correct = models[name].predict(frames, item.question) == (
                        item.question.answer_index
                    )
                    store.append(
                        OutcomeRecord(item.item_id, condition.name, name, correct)
                    )
            except Exception as exc:
                if on_error == "raise":
                    raise RuntimeError(
                        f"{item.item_id} failed under {condition.name}: {exc}"
                    ) from exc
                failures += 1
                print(f"  ! skipped {item.item_id} @ {condition.name}: {exc}")
        if cleanup:
            _cleanup_encodings(item, grid, config)
        if position % progress_every == 0:
            print(f"  {position}/{len(items)} items ({failures} cell failures)")

    if failures:
        print(
            f"\n{failures} (item, condition) cells failed and were skipped. "
            "Analysis trims to items complete across the whole grid; report the "
            "resulting item count."
        )


def summarise(results: dict[str, ModelOutcomes]) -> dict:
    """Paired stats for every condition against the reference, plus ranking checks.

    Every (condition, model) McNemar test belongs to one family, so the p-values
    are Holm-corrected across the whole grid before anything is called
    significant. Judged individually, eight tests at 0.05 would produce a false
    positive about a third of the time — the same order as the effect being
    looked for. Both the raw and adjusted values are reported; `significant`
    refers to the adjusted one.
    """
    if REFERENCE_CONDITION not in results:
        raise ValueError(
            f"reference condition {REFERENCE_CONDITION!r} absent; got {sorted(results)}"
        )
    reference = results[REFERENCE_CONDITION]

    stats_by_cell = {
        (condition, name): flip_stats(reference[name], outcomes)
        for condition, model_outcomes in results.items()
        if condition != REFERENCE_CONDITION
        for name, outcomes in model_outcomes.items()
    }
    adjusted = holm_adjusted(
        {f"{condition}:{name}": cell.mcnemar_p for (condition, name), cell in stats_by_cell.items()}
    )

    per_condition: dict[str, dict] = {}
    for condition, model_outcomes in results.items():
        if condition == REFERENCE_CONDITION:
            continue
        per_model = {}
        for name in model_outcomes:
            cell = asdict(stats_by_cell[(condition, name)])
            cell["mcnemar_p_holm"] = adjusted[f"{condition}:{name}"]
            cell["significant"] = cell["mcnemar_p_holm"] < BOOTSTRAP_ALPHA
            per_model[name] = cell
        per_condition[condition] = {
            "per_model": per_model,
            "ranking": (
                asdict(ranking_comparison(condition, reference, model_outcomes))
                if len(model_outcomes) >= 2
                else None
            ),
        }
    return {
        "n_tests_in_family": len(stats_by_cell),
        "correction": "holm-bonferroni",
        "conditions": per_condition,
    }


def save_summary(summary: dict, path: Path) -> None:
    """Write the summary as JSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
