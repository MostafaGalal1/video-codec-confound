"""Integration tests for encoding and probing. These need ffmpeg on PATH.

The invariant under test is that the fast probe path agrees with the slow one.
`probe(with_keyframes=False)` trusts the container's `nb_frames` header instead
of decoding, which is a large speedup and a silent correctness risk: a file
whose header disagrees with its actual frame count would shift every sampled
index without raising anything.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from vcc.config import CRF40, GOP_FIXED_LONG, GOP_SHORT, SOURCE
from vcc.encoding import (
    _count_frames_by_decoding,
    encode,
    keyframe_indices,
    probe,
    scan_frames,
)

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)

FRAMES = 90
RATE = 30


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A 90-frame clip with a scene cut at frame 45."""
    directory = tmp_path_factory.mktemp("clip")
    first, second, joined = (directory / n for n in ("a.mp4", "b.mp4", "clip.mp4"))
    for path, source in ((first, "testsrc"), (second, "smptebars")):
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
             "-i", f"{source}=size=160x120:rate={RATE}", "-t", "1.5",
             "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )
    listing = directory / "list.txt"
    listing.write_text(f"file '{first}'\nfile '{second}'\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-c", "copy", str(joined)],
        check=True,
    )
    return joined


class TestFrameCountAgreement:
    """The fast header path must not disagree with an actual decode."""

    def test_header_path_matches_decode_count(self, clip):
        assert probe(clip, with_keyframes=False).n_frames == _count_frames_by_decoding(clip)

    def test_keyframe_path_matches_header_path(self, clip):
        assert probe(clip).n_frames == probe(clip, with_keyframes=False).n_frames

    def test_count_is_the_expected_length(self, clip):
        assert probe(clip).n_frames == FRAMES

    def test_agreement_survives_re_encoding(self, clip, tmp_path):
        for condition in (CRF40, GOP_SHORT, GOP_FIXED_LONG):
            path = encode(clip, condition, tmp_path)
            fast = probe(path, with_keyframes=False).n_frames
            slow = _count_frames_by_decoding(path)
            assert fast == slow, f"{condition.name}: header {fast} != decoded {slow}"


class TestScanFrames:
    def test_returns_count_and_keyframes_together(self, clip):
        count, keyframes = scan_frames(clip)
        assert count == FRAMES
        assert 0 in keyframes

    def test_matches_the_standalone_keyframe_helper(self, clip):
        assert scan_frames(clip)[1] == keyframe_indices(clip)


class TestGopConditions:
    """The GOP conditions must actually change keyframe placement."""

    def test_fixed_long_gop_suppresses_scene_cut_keyframes(self, clip, tmp_path):
        path = encode(clip, GOP_FIXED_LONG, tmp_path)
        assert len(keyframe_indices(path)) == 1

    def test_short_gop_produces_many_keyframes(self, clip, tmp_path):
        path = encode(clip, GOP_SHORT, tmp_path)
        assert len(keyframe_indices(path)) >= FRAMES // 10

    def test_default_encoding_places_a_keyframe_at_the_scene_cut(self, clip, tmp_path):
        path = encode(clip, CRF40, tmp_path)
        # The cut is at frame 45; x264 scene detection should land a keyframe on it.
        assert any(abs(k - 45) <= 1 for k in keyframe_indices(path))


class TestPassthrough:
    def test_source_condition_returns_the_original_path(self, clip, tmp_path):
        assert encode(clip, SOURCE, tmp_path) == clip

    def test_missing_source_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="source video not found"):
            encode(tmp_path / "absent.mp4", CRF40, tmp_path)
