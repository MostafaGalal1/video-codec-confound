"""Tests for the decode backends.

The seek backends are the object of study, so what is asserted here is narrow:
the registry is honest about what it offers, unavailable backends fail loudly
rather than silently, and `compare` refuses to compare things that are not
comparable. Whether a given backend is frame-accurate is measured by
`scripts/decoder_divergence.py`, not asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

from vcc.decoding import (
    AVAILABLE_BACKENDS,
    REFERENCE_FOR,
    BackendUnavailable,
    DecodedFrames,
    available_backend_names,
    compare,
)


def frames(values: list[int], shape: tuple[int, int] = (2, 2)) -> np.ndarray:
    return np.stack(
        [np.full((*shape, 3), value, dtype=np.uint8) for value in values]
    )


def decoded(name: str, values: list[int], **kwargs) -> DecodedFrames:
    indices = tuple(range(len(values)))
    return DecodedFrames(name, indices, frames(values, **kwargs))


class TestRegistry:
    def test_decord_is_offered(self):
        # decord is what most published video-LLM eval code actually uses, so a
        # study of decode paths that omits it is measuring the wrong thing.
        assert "decord_batch" in AVAILABLE_BACKENDS

    def test_every_registered_backend_is_callable(self):
        assert all(callable(fn) for fn in AVAILABLE_BACKENDS.values())

    def test_available_names_are_a_subset_of_the_registry(self):
        assert set(available_backend_names()) <= set(AVAILABLE_BACKENDS)

    def test_pyav_backends_are_available_wherever_pyav_is(self):
        pytest.importorskip("av")
        assert "pyav_seek" in available_backend_names()

    def test_a_missing_library_raises_rather_than_returning_nothing(self):
        from vcc.decoding import _import_decord

        try:
            _import_decord()
        except BackendUnavailable as exc:
            assert "decord" in str(exc)


class TestReferencePairing:
    """Each seek backend is measured against a reference from its own library.

    Comparing across libraries measures YUV-to-RGB rounding as well as frame
    choice. That difference is small in magnitude (~0.7 mean absolute levels)
    but it makes every frame compare as non-identical, which reads as a total
    decode failure when the returned frames are in fact correct.
    """

    def test_every_seek_backend_has_a_reference(self):
        seek_backends = {"pyav_seek", "pyav_keyframe_only", "opencv_seek", "decord_batch"}
        assert seek_backends <= set(REFERENCE_FOR)

    def test_references_are_registered_backends(self):
        assert set(REFERENCE_FOR.values()) <= set(AVAILABLE_BACKENDS)

    def test_opencv_is_referenced_against_opencv(self):
        assert REFERENCE_FOR["opencv_seek"] == "opencv_sequential"

    def test_decord_is_referenced_against_decord(self):
        assert REFERENCE_FOR["decord_batch"] == "decord_sequential"

    def test_pyav_backends_use_the_pyav_reference(self):
        assert REFERENCE_FOR["pyav_seek"] == "sequential"
        assert REFERENCE_FOR["pyav_keyframe_only"] == "sequential"

    def test_no_backend_is_its_own_reference(self):
        assert all(name != reference for name, reference in REFERENCE_FOR.items())


class TestDecodedFrames:
    def test_rejects_a_frame_count_that_does_not_match_the_request(self):
        with pytest.raises(ValueError, match="for 3 requested indices"):
            DecodedFrames("x", (0, 1, 2), frames([1, 2]))

    def test_accepts_a_matching_count(self):
        assert decoded("x", [1, 2, 3]).frames.shape[0] == 3


class TestCompare:
    def test_identical_decodes_agree(self):
        report = compare(decoded("a", [1, 2, 3]), decoded("b", [1, 2, 3]))
        assert report.agrees
        assert report.frac_identical == 1.0
        assert report.mean_abs_diff == 0.0

    def test_counts_only_exactly_equal_frames_as_identical(self):
        report = compare(decoded("a", [1, 2, 3]), decoded("b", [1, 9, 3]))
        assert not report.agrees
        assert report.n_identical == 2
        assert report.frac_identical == pytest.approx(2 / 3)

    def test_reports_the_largest_single_pixel_difference(self):
        report = compare(decoded("a", [0, 0]), decoded("b", [0, 200]))
        assert report.max_abs_diff == 200.0

    def test_mean_abs_diff_averages_over_every_pixel_not_every_frame(self):
        # One of two frames differs by 200 everywhere, so the mean is 100.
        report = compare(decoded("a", [0, 0]), decoded("b", [0, 200]))
        assert report.mean_abs_diff == pytest.approx(100.0)

    def test_carries_both_backend_names(self):
        report = compare(decoded("seq", [1]), decoded("decord_batch", [1]))
        assert (report.backend_a, report.backend_b) == ("seq", "decord_batch")

    def test_rejects_different_requested_indices(self):
        first = DecodedFrames("a", (0, 5), frames([1, 2]))
        second = DecodedFrames("b", (0, 9), frames([1, 2]))
        with pytest.raises(ValueError, match="different requested indices"):
            compare(first, second)

    def test_rejects_mismatched_resolutions(self):
        # A backend that silently resizes would otherwise look like a pixel
        # difference rather than the configuration error it is.
        first = decoded("a", [1, 2])
        second = decoded("b", [1, 2], shape=(4, 4))
        with pytest.raises(ValueError, match="frame shape mismatch"):
            compare(first, second)
