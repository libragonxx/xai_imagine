"""Unit tests for grok.video_utils."""

from pathlib import Path
from unittest.mock import ANY, MagicMock, patch, call

import numpy as np
import pytest

from xai_imagine.video_utils import inject_anchor_frames, split_video, stitch_videos, trim_clip_start


def _mock_clip(duration: float) -> MagicMock:
    clip = MagicMock()
    clip.duration = duration
    clip.__enter__ = MagicMock(return_value=clip)
    clip.__exit__ = MagicMock(return_value=False)
    return clip


class TestSplitVideo:
    def test_short_clip_returns_source_unchanged(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=5.0)

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            result = split_video(src, max_duration=8.0)

        assert result == [src]
        mock_clip.write_videofile.assert_not_called()

    def test_exact_boundary_returns_source_unchanged(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=8.0)

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            result = split_video(src, max_duration=8.0)

        assert result == [src]

    def test_long_clip_produces_correct_chunk_paths(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=20.0)
        sub_clip = MagicMock()
        mock_clip.subclipped.return_value = sub_clip

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            result = split_video(src, max_duration=8.0)

        # 0-8, 8-16, 16-20 → 3 chunks
        assert len(result) == 3
        assert result[0] == tmp_path / "video_chunk000.mp4"
        assert result[1] == tmp_path / "video_chunk001.mp4"
        assert result[2] == tmp_path / "video_chunk002.mp4"

    def test_split_video_uses_tmp_dir(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        out_dir = tmp_path / "chunks"
        out_dir.mkdir()
        mock_clip = _mock_clip(duration=20.0)
        mock_clip.subclipped.return_value = MagicMock()

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            result = split_video(src, max_duration=8.0, tmp_dir=out_dir)

        assert len(result) == 3
        for p in result:
            assert p.parent == out_dir

    def test_long_clip_subclipped_with_correct_bounds(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=20.0)
        sub_clip = MagicMock()
        mock_clip.subclipped.return_value = sub_clip

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            split_video(src, max_duration=8.0)

        assert mock_clip.subclipped.call_count == 3
        mock_clip.subclipped.assert_any_call(0.0, 8.0)
        mock_clip.subclipped.assert_any_call(8.0, 16.0)
        mock_clip.subclipped.assert_any_call(16.0, 20.0)

    def test_write_videofile_called_with_logger_none(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=10.0)
        sub_clip = MagicMock()
        mock_clip.subclipped.return_value = sub_clip

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            split_video(src, max_duration=8.0)

        for c in sub_clip.write_videofile.call_args_list:
            assert c.kwargs.get("logger") is None or c.args[-1] is None or "logger" not in c.kwargs or c.kwargs["logger"] is None

    def test_clip_closed_on_success(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=5.0)

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            split_video(src, max_duration=8.0)

        mock_clip.close.assert_called_once()

    def test_clip_closed_on_exception(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.touch()
        mock_clip = _mock_clip(duration=20.0)
        mock_clip.subclipped.side_effect = RuntimeError("boom")

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            with pytest.raises(RuntimeError):
                split_video(src, max_duration=8.0)

        mock_clip.close.assert_called_once()


class TestStitchVideos:
    def test_returns_output_path(self, tmp_path):
        paths = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
        output = tmp_path / "out.mp4"

        mock_clip_a = _mock_clip(duration=5.0)
        mock_clip_b = _mock_clip(duration=5.0)
        final_clip = MagicMock()

        with (
            patch("xai_imagine.video_utils.VideoFileClip", side_effect=[mock_clip_a, mock_clip_b]),
            patch("xai_imagine.video_utils.concatenate_videoclips", return_value=final_clip),
        ):
            result = stitch_videos(paths, output)

        assert result == output
        final_clip.write_videofile.assert_called_once_with(str(output), logger=None)

    def test_all_clips_closed_on_success(self, tmp_path):
        paths = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
        output = tmp_path / "out.mp4"

        mock_clip_a = _mock_clip(duration=5.0)
        mock_clip_b = _mock_clip(duration=5.0)
        final_clip = MagicMock()

        with (
            patch("xai_imagine.video_utils.VideoFileClip", side_effect=[mock_clip_a, mock_clip_b]),
            patch("xai_imagine.video_utils.concatenate_videoclips", return_value=final_clip),
        ):
            stitch_videos(paths, output)

        mock_clip_a.close.assert_called_once()
        mock_clip_b.close.assert_called_once()

    def test_all_clips_closed_on_exception(self, tmp_path):
        paths = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
        output = tmp_path / "out.mp4"

        mock_clip_a = _mock_clip(duration=5.0)
        mock_clip_b = _mock_clip(duration=5.0)
        final_clip = MagicMock()
        final_clip.write_videofile.side_effect = RuntimeError("write failed")

        with (
            patch("xai_imagine.video_utils.VideoFileClip", side_effect=[mock_clip_a, mock_clip_b]),
            patch("xai_imagine.video_utils.concatenate_videoclips", return_value=final_clip),
        ):
            with pytest.raises(RuntimeError):
                stitch_videos(paths, output)

        mock_clip_a.close.assert_called_once()
        mock_clip_b.close.assert_called_once()

    def test_stitch_videos_with_crossfade(self, tmp_path):
        paths = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
        output = tmp_path / "out.mp4"

        mock_clip_a = _mock_clip(duration=5.0)
        mock_clip_b = _mock_clip(duration=5.0)
        final_clip = MagicMock()

        with (
            patch("xai_imagine.video_utils.VideoFileClip", side_effect=[mock_clip_a, mock_clip_b]),
            patch("xai_imagine.video_utils.concatenate_videoclips", return_value=final_clip) as mock_concat,
            patch("xai_imagine.video_utils.CrossFadeIn") as mock_cfin,
            patch("xai_imagine.video_utils.CrossFadeOut") as mock_cfout,
            patch("xai_imagine.video_utils.AudioFadeIn") as mock_afin,
            patch("xai_imagine.video_utils.AudioFadeOut") as mock_afout,
        ):
            result = stitch_videos(paths, output, crossfade_duration=0.5)

        assert result == output
        mock_cfin.assert_called_once_with(0.5)
        mock_cfout.assert_called_once_with(0.5)
        mock_afin.assert_called_once_with(0.5)
        mock_afout.assert_called_once_with(0.5)
        mock_concat.assert_called_once_with(ANY, method="compose", padding=-0.5)


class TestInjectAnchorFrames:
    def test_returns_zero_for_first_chunk(self, tmp_path):
        chunk0 = tmp_path / "chunk000.mp4"
        chunk0.touch()

        result = inject_anchor_frames([chunk0])

        assert result == [0.0]

    def test_prepends_last_frame_to_subsequent_chunks(self, tmp_path):
        chunk0 = tmp_path / "chunk000.mp4"
        chunk1 = tmp_path / "chunk001.mp4"
        chunk0.touch()
        chunk1.touch()

        fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)

        prev_clip = MagicMock()
        prev_clip.fps = 30.0
        prev_clip.duration = 5.0
        prev_clip.get_frame.return_value = fake_frame

        curr_clip = MagicMock()
        curr_clip.fps = 30.0

        modified_clip = MagicMock()
        # write_videofile must create the file so the subsequent rename succeeds
        modified_clip.write_videofile.side_effect = lambda path, **kw: Path(path).touch()

        with (
            patch("xai_imagine.video_utils.VideoFileClip", side_effect=[prev_clip, curr_clip]),
            patch("xai_imagine.video_utils.ImageClip") as mock_image_clip,
            patch("xai_imagine.video_utils.concatenate_videoclips", return_value=modified_clip),
        ):
            result = inject_anchor_frames([chunk0, chunk1])

        assert result[0] == 0.0
        assert result[1] == pytest.approx(1.0 / 30.0)
        mock_image_clip.assert_called_once_with(fake_frame)
        # writes to a sidecar temp file (not chunk1 directly) to avoid read/write collision
        expected_tmp = chunk1.with_name(chunk1.stem + "_inj.mp4")
        modified_clip.write_videofile.assert_called_once_with(str(expected_tmp), logger=None)


class TestTrimClipStart:
    def test_subclipped_with_correct_start_time(self, tmp_path):
        src = tmp_path / "clip.mp4"
        src.touch()
        out = tmp_path / "trimmed.mp4"

        mock_clip = _mock_clip(duration=5.0)
        trimmed_clip = MagicMock()
        mock_clip.subclipped.return_value = trimmed_clip

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            result = trim_clip_start(src, 0.5, out)

        assert result == out
        mock_clip.subclipped.assert_called_once_with(0.5, 5.0)
        trimmed_clip.write_videofile.assert_called_once_with(str(out), logger=None)

    def test_clip_closed_after_trim(self, tmp_path):
        src = tmp_path / "clip.mp4"
        src.touch()
        out = tmp_path / "trimmed.mp4"

        mock_clip = _mock_clip(duration=5.0)
        mock_clip.subclipped.return_value = MagicMock()

        with patch("xai_imagine.video_utils.VideoFileClip", return_value=mock_clip):
            trim_clip_start(src, 0.1, out)

        mock_clip.close.assert_called_once()
