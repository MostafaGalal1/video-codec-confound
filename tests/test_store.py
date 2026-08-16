"""Tests for the resumable outcome store."""

from __future__ import annotations

import json

import pytest

from vcc.store import (
    OutcomeRecord,
    OutcomeStore,
    complete_items,
    trim_to_common_items,
)


def record(item="i0", condition="source", model="m1", correct=True):
    return OutcomeRecord(item, condition, model, correct)


class TestRoundTrip:
    def test_appends_and_reads_back(self, tmp_path):
        path = tmp_path / "out.jsonl"
        with OutcomeStore(path) as store:
            store.append(record("a"))
            store.append(record("b", correct=False))
        assert [r.item_id for r in OutcomeStore(path).read_all()] == ["a", "b"]

    def test_preserves_correctness(self, tmp_path):
        path = tmp_path / "out.jsonl"
        with OutcomeStore(path) as store:
            store.append(record("a", correct=False))
        assert OutcomeStore(path).read_all()[0].correct is False

    def test_reading_absent_file_is_empty(self, tmp_path):
        assert OutcomeStore(tmp_path / "nothing.jsonl").read_all() == ()

    def test_creates_parent_directories(self, tmp_path):
        path = tmp_path / "deep" / "nested" / "out.jsonl"
        with OutcomeStore(path) as store:
            store.append(record())
        assert path.is_file()

    def test_append_outside_context_manager_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="context manager"):
            OutcomeStore(tmp_path / "out.jsonl").append(record())


class TestResume:
    def test_completed_keys_allow_skipping(self, tmp_path):
        path = tmp_path / "out.jsonl"
        with OutcomeStore(path) as store:
            store.append(record("a", "source", "m1"))
        assert ("a", "source", "m1") in OutcomeStore(path).completed()
        assert ("a", "crf40", "m1") not in OutcomeStore(path).completed()

    def test_second_session_appends_rather_than_truncating(self, tmp_path):
        path = tmp_path / "out.jsonl"
        with OutcomeStore(path) as store:
            store.append(record("a"))
        with OutcomeStore(path) as store:
            store.append(record("b"))
        assert len(OutcomeStore(path).read_all()) == 2

    def test_truncated_final_line_is_dropped(self, tmp_path):
        path = tmp_path / "out.jsonl"
        path.write_text(record("a").to_json() + "\n{\"item_id\": \"b\"", encoding="utf-8")
        assert [r.item_id for r in OutcomeStore(path).read_all()] == ["a"]

    def test_corrupt_middle_line_raises(self, tmp_path):
        path = tmp_path / "out.jsonl"
        path.write_text(
            "\n".join(["{ broken", record("b").to_json(), record("c").to_json()]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="line 1 is corrupt"):
            OutcomeStore(path).read_all()

    def test_rejects_record_missing_fields(self, tmp_path):
        path = tmp_path / "out.jsonl"
        path.write_text(
            json.dumps({"item_id": "a", "condition": "source"}) + "\n" + record("b").to_json(),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="is corrupt"):
            OutcomeStore(path).read_all()


class TestToGrid:
    def test_reshapes_by_condition_and_model(self, tmp_path):
        path = tmp_path / "out.jsonl"
        with OutcomeStore(path) as store:
            store.append(record("a", "source", "m1", True))
            store.append(record("a", "crf40", "m1", False))
            store.append(record("a", "source", "m2", True))
        grid = OutcomeStore(path).to_grid()
        assert set(grid) == {"source", "crf40"}
        assert set(grid["source"]) == {"m1", "m2"}
        assert grid["crf40"]["m1"][0].correct is False


class TestCompleteItems:
    def build(self, tmp_path, records):
        path = tmp_path / "out.jsonl"
        with OutcomeStore(path) as store:
            for r in records:
                store.append(r)
        return OutcomeStore(path).to_grid()

    def test_only_items_present_in_every_cell(self, tmp_path):
        grid = self.build(
            tmp_path,
            [
                record("a", "source", "m1"),
                record("a", "crf40", "m1"),
                record("b", "source", "m1"),  # b never scored under crf40
            ],
        )
        assert complete_items(grid, ("source", "crf40"), ("m1",)) == {"a"}

    def test_requires_presence_for_every_model(self, tmp_path):
        grid = self.build(
            tmp_path,
            [
                record("a", "source", "m1"),
                record("a", "source", "m2"),
                record("b", "source", "m1"),
            ],
        )
        assert complete_items(grid, ("source",), ("m1", "m2")) == {"a"}

    def test_empty_when_no_conditions(self, tmp_path):
        grid = self.build(tmp_path, [record("a")])
        assert complete_items(grid, (), ("m1",)) == set()

    def test_trim_restricts_every_cell(self, tmp_path):
        grid = self.build(
            tmp_path,
            [record("a", "source", "m1"), record("b", "source", "m1")],
        )
        trimmed = trim_to_common_items(grid, {"a"})
        assert [o.item_id for o in trimmed["source"]["m1"]] == ["a"]
