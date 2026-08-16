"""Tests for manifest loading and run configuration validation."""

from __future__ import annotations

import json

import pytest

from vcc.benchmark import load_manifest, missing_videos
from vcc.runner import RunConfig


def write_manifest(tmp_path, rows):
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def row(item_id="i0", video="v.mp4", answer_index=0):
    return {
        "item_id": item_id,
        "video": video,
        "question": "What happens first?",
        "options": ["A thing", "Another thing"],
        "answer_index": answer_index,
    }


class TestLoadManifest:
    def test_loads_items(self, tmp_path):
        path = write_manifest(tmp_path, [row("a"), row("b")])
        items = load_manifest(path)
        assert [i.item_id for i in items] == ["a", "b"]

    def test_resolves_video_paths_relative_to_manifest(self, tmp_path):
        path = write_manifest(tmp_path, [row(video="videos/clip.mp4")])
        assert load_manifest(path)[0].video_path == tmp_path / "videos" / "clip.mp4"

    def test_keeps_absolute_video_paths(self, tmp_path):
        path = write_manifest(tmp_path, [row(video="/data/clip.mp4")])
        assert str(load_manifest(path)[0].video_path) == "/data/clip.mp4"

    def test_limit_truncates(self, tmp_path):
        path = write_manifest(tmp_path, [row(f"i{n}") for n in range(10)])
        assert len(load_manifest(path, limit=3)) == 3

    def test_ignores_blank_lines(self, tmp_path):
        path = tmp_path / "m.jsonl"
        path.write_text(json.dumps(row("a")) + "\n\n" + json.dumps(row("b")), encoding="utf-8")
        assert len(load_manifest(path)) == 2


class TestManifestValidation:
    def test_rejects_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="manifest not found"):
            load_manifest(tmp_path / "nope.jsonl")

    def test_rejects_empty_manifest(self, tmp_path):
        path = tmp_path / "m.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(ValueError, match="contained no items"):
            load_manifest(path)

    def test_rejects_invalid_json(self, tmp_path):
        path = tmp_path / "m.jsonl"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="line 1: invalid JSON"):
            load_manifest(path)

    def test_rejects_missing_fields(self, tmp_path):
        path = write_manifest(tmp_path, [{"item_id": "a", "video": "v.mp4"}])
        with pytest.raises(ValueError, match="missing field"):
            load_manifest(path)

    def test_rejects_duplicate_item_ids(self, tmp_path):
        path = write_manifest(tmp_path, [row("dup"), row("dup")])
        with pytest.raises(ValueError, match="duplicate item_id"):
            load_manifest(path)

    def test_rejects_out_of_range_answer_index(self, tmp_path):
        path = write_manifest(tmp_path, [row(answer_index=5)])
        with pytest.raises(ValueError, match="outside 0..1"):
            load_manifest(path)


class TestMissingVideos:
    def test_reports_absent_videos(self, tmp_path):
        path = write_manifest(tmp_path, [row("a", "gone.mp4")])
        assert len(missing_videos(load_manifest(path))) == 1

    def test_empty_when_all_present(self, tmp_path):
        (tmp_path / "there.mp4").write_bytes(b"x")
        path = write_manifest(tmp_path, [row("a", "there.mp4")])
        assert missing_videos(load_manifest(path)) == ()


class TestRunConfig:
    def test_accepts_valid_settings(self, tmp_path):
        config = RunConfig(work_dir=tmp_path, convention="linspace", backend="sequential")
        assert config.num_frames > 0

    def test_rejects_unknown_convention(self, tmp_path):
        with pytest.raises(ValueError, match="unknown convention"):
            RunConfig(work_dir=tmp_path, convention="magic")

    def test_rejects_unknown_backend(self, tmp_path):
        with pytest.raises(ValueError, match="unknown backend"):
            RunConfig(work_dir=tmp_path, backend="telepathy")

    def test_rejects_non_positive_frame_count(self, tmp_path):
        with pytest.raises(ValueError, match="num_frames must be positive"):
            RunConfig(work_dir=tmp_path, num_frames=0)
