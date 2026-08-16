"""Tests for the cross-model input-identity check.

Models scored in separate passes must have read the same re-encoded files. That
is guaranteed by construction only while the files survive between passes, so it
is checked rather than assumed.
"""

from __future__ import annotations

import pytest

from vcc.verify import compare_fingerprints, fingerprint_encodings


def write_tree(root, files: dict[str, bytes]) -> None:
    for name, payload in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


class TestFingerprintEncodings:
    def test_hashes_every_file_under_the_root(self, tmp_path):
        write_tree(tmp_path, {"crf23/a.mp4": b"aaa", "crf40/b.mp4": b"bbb"})
        assert set(fingerprint_encodings(tmp_path)) == {"crf23/a.mp4", "crf40/b.mp4"}

    def test_keys_are_relative_so_roots_can_be_compared(self, tmp_path):
        write_tree(tmp_path / "one", {"crf23/a.mp4": b"aaa"})
        write_tree(tmp_path / "two", {"crf23/a.mp4": b"aaa"})
        first = fingerprint_encodings(tmp_path / "one")
        second = fingerprint_encodings(tmp_path / "two")
        assert first == second

    def test_identical_bytes_hash_identically(self, tmp_path):
        write_tree(tmp_path, {"crf23/a.mp4": b"same", "crf23/b.mp4": b"same"})
        digests = fingerprint_encodings(tmp_path)
        assert digests["crf23/a.mp4"] == digests["crf23/b.mp4"]

    def test_a_single_changed_byte_changes_the_digest(self, tmp_path):
        write_tree(tmp_path, {"crf23/a.mp4": b"payload"})
        before = fingerprint_encodings(tmp_path)
        write_tree(tmp_path, {"crf23/a.mp4": b"payloae"})
        assert fingerprint_encodings(tmp_path) != before

    def test_missing_root_returns_nothing_rather_than_raising(self, tmp_path):
        # A run that never encoded anything is not an error here; the comparison
        # below is what decides whether that is a problem.
        assert fingerprint_encodings(tmp_path / "absent") == {}

    def test_empty_root_returns_nothing(self, tmp_path):
        assert fingerprint_encodings(tmp_path) == {}


class TestCompareFingerprints:
    def test_matching_snapshots_are_identical(self, tmp_path):
        snapshot = {"crf23/a.mp4": "deadbeef"}
        report = compare_fingerprints({"m1": snapshot, "m2": dict(snapshot)})
        assert report.identical
        assert report.differing == ()
        assert report.n_files == 1

    def test_changed_content_is_reported(self):
        report = compare_fingerprints(
            {"m1": {"crf23/a.mp4": "aaaa"}, "m2": {"crf23/a.mp4": "bbbb"}}
        )
        assert not report.identical
        assert report.differing == ("crf23/a.mp4",)

    def test_a_file_present_for_only_one_model_counts_as_differing(self):
        report = compare_fingerprints(
            {"m1": {"crf23/a.mp4": "aaaa"}, "m2": {}}
        )
        assert not report.identical
        assert report.differing == ("crf23/a.mp4",)

    def test_differing_files_are_sorted_for_stable_reporting(self):
        report = compare_fingerprints(
            {
                "m1": {"z.mp4": "1", "a.mp4": "1"},
                "m2": {"z.mp4": "2", "a.mp4": "2"},
            }
        )
        assert report.differing == ("a.mp4", "z.mp4")

    def test_a_single_model_is_trivially_identical(self):
        report = compare_fingerprints({"m1": {"crf23/a.mp4": "aaaa"}})
        assert report.identical

    def test_describe_names_the_verdict(self):
        report = compare_fingerprints({"m1": {"a.mp4": "1"}, "m2": {"a.mp4": "2"}})
        text = report.describe()
        assert "a.mp4" in text
        assert "1 of 1" in text

    def test_describe_reports_a_clean_result(self):
        report = compare_fingerprints({"m1": {"a.mp4": "1"}, "m2": {"a.mp4": "1"}})
        assert "identical" in report.describe()

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError, match="at least one model"):
            compare_fingerprints({})
