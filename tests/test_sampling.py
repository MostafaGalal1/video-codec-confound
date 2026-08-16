"""Tests for frame index conventions. Expected values are hand-computed."""

from __future__ import annotations

import pytest

from vcc.sampling import (
    fps_indices,
    linspace_indices,
    overlap,
    segment_center_indices,
    snap_to_keyframes,
    stride_indices,
)


class TestLinspace:
    def test_includes_both_endpoints(self):
        assert linspace_indices(100, 4) == (0, 33, 66, 99)

    def test_single_frame_takes_first(self):
        assert linspace_indices(100, 1) == (0,)

    def test_never_exceeds_last_index(self):
        assert max(linspace_indices(7, 32)) == 6


class TestSegmentCenter:
    def test_takes_segment_midpoints(self):
        # segments [0,25) [25,50) [50,75) [75,100) -> centres 12.5, 37.5, 62.5, 87.5
        assert segment_center_indices(100, 4) == (12, 37, 62, 87)

    def test_excludes_first_and_last_frame(self):
        indices = segment_center_indices(100, 4)
        assert 0 not in indices
        assert 99 not in indices


class TestStride:
    def test_uses_truncated_integer_stride(self):
        assert stride_indices(100, 4) == (0, 25, 50, 75)

    def test_truncation_biases_toward_the_start(self):
        # 100 // 3 == 33, so the last sampled frame is 66 and the tail is dropped
        assert stride_indices(100, 3) == (0, 33, 66)

    def test_returns_at_most_num_frames(self):
        assert len(stride_indices(100, 7)) == 7


class TestConventionsDisagree:
    """The headline: three published conventions, near-disjoint frame sets."""

    def test_linspace_and_segment_center_share_no_frames(self):
        assert overlap(linspace_indices(100, 4), segment_center_indices(100, 4)) == 0.0

    def test_linspace_and_stride_share_only_frame_zero(self):
        shared = set(linspace_indices(100, 4)) & set(stride_indices(100, 4))
        assert shared == {0}

    def test_disagreement_persists_at_realistic_settings(self):
        # 32 frames from a 30fps 5-minute video, the common evaluation setting
        total, n = 9000, 32
        assert overlap(linspace_indices(total, n), segment_center_indices(total, n)) < 0.05


class TestFpsIndices:
    def test_downsamples_by_the_fps_ratio(self):
        assert fps_indices(100, source_fps=30.0, target_fps=30.0) == tuple(range(100))

    def test_one_fps_from_thirty_fps(self):
        assert fps_indices(90, source_fps=30.0, target_fps=1.0) == (0, 30, 60)

    def test_rejects_non_positive_fps(self):
        with pytest.raises(ValueError, match="fps values must be positive"):
            fps_indices(100, source_fps=0.0, target_fps=1.0)


class TestSnapToKeyframes:
    def test_snaps_back_to_preceding_keyframe(self):
        assert snap_to_keyframes((0, 33, 66, 99), (0, 50)) == (0, 0, 50, 50)

    def test_dense_keyframes_barely_move_the_request(self):
        dense = tuple(range(0, 100, 10))
        assert snap_to_keyframes((0, 33, 66, 99), dense) == (0, 30, 60, 90)

    def test_gop_structure_changes_which_frames_are_returned(self):
        """Same request, two encodings, different pixels."""
        requested = (0, 33, 66, 99)
        sparse = snap_to_keyframes(requested, (0, 50))
        dense = snap_to_keyframes(requested, tuple(range(0, 100, 10)))
        assert sparse != dense
        assert overlap(sparse, dense) < 1.0

    def test_rejects_empty_keyframe_list(self):
        with pytest.raises(ValueError, match="empty keyframe list"):
            snap_to_keyframes((0, 1), ())


class TestValidation:
    @pytest.mark.parametrize("convention", [linspace_indices, segment_center_indices, stride_indices])
    def test_rejects_non_positive_totals(self, convention):
        with pytest.raises(ValueError, match="total_frames must be positive"):
            convention(0, 4)

    @pytest.mark.parametrize("convention", [linspace_indices, segment_center_indices, stride_indices])
    def test_rejects_non_positive_frame_counts(self, convention):
        with pytest.raises(ValueError, match="num_frames must be positive"):
            convention(100, 0)
