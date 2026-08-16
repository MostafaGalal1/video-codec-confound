"""Tests for benchmark conversion.

Answer resolution gets the most coverage here: it is the one step whose silent
failure would corrupt every accuracy number downstream rather than crashing.
"""

from __future__ import annotations

import json

import pytest

from vcc.converters import (
    AnswerResolutionError,
    build_video_index,
    convert_dataset,
    convert_task,
    resolve_answer_index,
)


def make_video(root, relative):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake")
    return path


class TestResolveAnswerIndex:
    def test_exact_match(self):
        assert resolve_answer_index(("sits", "stands", "walks"), "stands") == 1

    def test_matches_first_option(self):
        assert resolve_answer_index(("sits", "stands"), "sits") == 0

    def test_tolerates_case_and_whitespace(self):
        assert resolve_answer_index(("He  Sits", "stands"), "he sits") == 0

    def test_rejects_answer_absent_from_candidates(self):
        with pytest.raises(AnswerResolutionError, match="matches no candidate"):
            resolve_answer_index(("sits", "stands"), "runs")

    def test_rejects_duplicate_candidates(self):
        with pytest.raises(AnswerResolutionError, match="matches 2 candidates"):
            resolve_answer_index(("sits", "sits"), "sits")

    def test_rejects_ambiguous_loose_match(self):
        # Both candidates normalise to "he sits"; the answer matches neither exactly.
        with pytest.raises(AnswerResolutionError, match="loosely matches 2"):
            resolve_answer_index(("He sits", "he  SITS"), "HE SITS")

    def test_punctuation_is_not_stripped_when_normalising(self):
        # Normalisation collapses whitespace and case only. Anything looser risks
        # matching a different candidate, which would silently mislabel the item.
        with pytest.raises(AnswerResolutionError, match="matches no candidate"):
            resolve_answer_index(("he sits", "he stands"), "he sits!!")

    def test_rejects_empty_candidates(self):
        with pytest.raises(AnswerResolutionError, match="no candidates"):
            resolve_answer_index((), "anything")

    def test_exact_match_wins_over_loose_duplicate(self):
        # "sits" matches index 0 exactly; index 1 only matches loosely.
        assert resolve_answer_index(("sits", "SITS "), "sits") == 0


class TestBuildVideoIndex:
    def test_indexes_videos_recursively(self, tmp_path):
        make_video(tmp_path, "a/one.mp4")
        make_video(tmp_path, "b/c/two.webm")
        index = build_video_index(tmp_path)
        assert set(index) == {"one.mp4", "two.webm"}

    def test_ignores_non_video_files(self, tmp_path):
        make_video(tmp_path, "a/one.mp4")
        (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
        assert set(build_video_index(tmp_path)) == {"one.mp4"}

    def test_records_every_path_for_a_repeated_basename(self, tmp_path):
        make_video(tmp_path, "x/dup.mp4")
        make_video(tmp_path, "y/dup.mp4")
        assert len(build_video_index(tmp_path)["dup.mp4"]) == 2

    def test_rejects_missing_root(self, tmp_path):
        with pytest.raises(NotADirectoryError):
            build_video_index(tmp_path / "absent")


def annotation(video="clip.mp4", answer="stands"):
    return {
        "video": video,
        "question": "What does he do?",
        "candidates": ["sits", "stands"],
        "answer": answer,
    }


class TestConvertTask:
    def test_produces_rows_with_resolved_answer_index(self, tmp_path):
        make_video(tmp_path, "action_count/clip.mp4")
        index = build_video_index(tmp_path)
        rows, skipped = convert_task([annotation()], "action_count", index, tmp_path)
        assert skipped == []
        assert rows[0]["answer_index"] == 1
        assert rows[0]["options"] == ["sits", "stands"]

    def test_item_ids_are_stable_and_task_scoped(self, tmp_path):
        make_video(tmp_path, "action_count/clip.mp4")
        index = build_video_index(tmp_path)
        rows, _ = convert_task([annotation(), annotation()], "action_count", index, tmp_path)
        assert [r["item_id"] for r in rows] == ["action_count_00000", "action_count_00001"]

    def test_skips_and_reports_missing_video(self, tmp_path):
        rows, skipped = convert_task([annotation()], "action_count", {}, tmp_path)
        assert rows == []
        assert "not found" in skipped[0].reason

    def test_skips_and_reports_unresolvable_answer(self, tmp_path):
        make_video(tmp_path, "action_count/clip.mp4")
        index = build_video_index(tmp_path)
        rows, skipped = convert_task(
            [annotation(answer="runs")], "action_count", index, tmp_path
        )
        assert rows == []
        assert "matches no candidate" in skipped[0].reason

    def test_skips_and_reports_missing_field(self, tmp_path):
        make_video(tmp_path, "action_count/clip.mp4")
        index = build_video_index(tmp_path)
        broken = {"video": "clip.mp4", "question": "q", "candidates": ["a", "b"]}
        rows, skipped = convert_task([broken], "action_count", index, tmp_path)
        assert rows == []
        assert "missing field" in skipped[0].reason

    def test_one_bad_item_does_not_drop_the_good_ones(self, tmp_path):
        make_video(tmp_path, "action_count/clip.mp4")
        index = build_video_index(tmp_path)
        rows, skipped = convert_task(
            [annotation(), annotation(answer="runs"), annotation()],
            "action_count",
            index,
            tmp_path,
        )
        assert len(rows) == 2 and len(skipped) == 1

    def test_prefers_the_task_scoped_path_when_basename_repeats(self, tmp_path):
        make_video(tmp_path, "action_count/clip.mp4")
        make_video(tmp_path, "other_task/clip.mp4")
        index = build_video_index(tmp_path)
        rows, _ = convert_task([annotation()], "action_count", index, tmp_path)
        assert "action_count" in rows[0]["video"]


class TestConvertDataset:
    def test_writes_manifest_and_reports_counts(self, tmp_path):
        ann_dir = tmp_path / "json"
        ann_dir.mkdir()
        (ann_dir / "action_count.json").write_text(
            json.dumps([annotation(), annotation()]), encoding="utf-8"
        )
        video_root = tmp_path / "video"
        make_video(video_root, "action_count/clip.mp4")
        output = tmp_path / "out" / "manifest.jsonl"

        report = convert_dataset(
            ann_dir, video_root, output, tasks=("action_count",)
        )
        assert report.written == 2
        assert len(output.read_text(encoding="utf-8").strip().splitlines()) == 2

    def test_absent_task_file_is_reported_not_raised(self, tmp_path):
        ann_dir = tmp_path / "json"
        ann_dir.mkdir()
        video_root = tmp_path / "video"
        video_root.mkdir()
        report = convert_dataset(
            ann_dir, video_root, tmp_path / "m.jsonl", tasks=("nope",)
        )
        assert report.written == 0
        assert "task annotation file absent" in report.skip_reasons

    def test_per_task_limit_truncates(self, tmp_path):
        ann_dir = tmp_path / "json"
        ann_dir.mkdir()
        (ann_dir / "action_count.json").write_text(
            json.dumps([annotation()] * 10), encoding="utf-8"
        )
        video_root = tmp_path / "video"
        make_video(video_root, "action_count/clip.mp4")
        report = convert_dataset(
            ann_dir, video_root, tmp_path / "m.jsonl",
            tasks=("action_count",), per_task_limit=3,
        )
        assert report.written == 3

    def test_accepts_jsonl_annotation_files(self, tmp_path):
        ann_dir = tmp_path / "json"
        ann_dir.mkdir()
        (ann_dir / "action_count.json").write_text(
            "\n".join(json.dumps(annotation()) for _ in range(2)), encoding="utf-8"
        )
        video_root = tmp_path / "video"
        make_video(video_root, "action_count/clip.mp4")
        report = convert_dataset(
            ann_dir, video_root, tmp_path / "m.jsonl", tasks=("action_count",)
        )
        assert report.written == 2

    def test_report_describes_skip_reasons(self, tmp_path):
        ann_dir = tmp_path / "json"
        ann_dir.mkdir()
        (ann_dir / "action_count.json").write_text(
            json.dumps([annotation(answer="runs")]), encoding="utf-8"
        )
        video_root = tmp_path / "video"
        make_video(video_root, "action_count/clip.mp4")
        report = convert_dataset(
            ann_dir, video_root, tmp_path / "m.jsonl", tasks=("action_count",)
        )
        assert "skipped 1" in report.describe()


class TestManifestRoundTrip:
    def test_converted_manifest_loads_with_the_benchmark_loader(self, tmp_path):
        from vcc.benchmark import load_manifest, missing_videos

        ann_dir = tmp_path / "json"
        ann_dir.mkdir()
        (ann_dir / "action_count.json").write_text(
            json.dumps([annotation()]), encoding="utf-8"
        )
        video_root = tmp_path / "video"
        make_video(video_root, "action_count/clip.mp4")
        output = tmp_path / "manifest.jsonl"
        convert_dataset(ann_dir, video_root, output, tasks=("action_count",))

        items = load_manifest(output)
        assert len(items) == 1
        assert missing_videos(items) == ()
        assert items[0].question.answer_index == 1
