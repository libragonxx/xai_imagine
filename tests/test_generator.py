import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

from xai_imagine.generator import GrokGenerator
from xai_imagine.models import GeneratedImage, GeneratedVideo


FAKE_IMAGE = GeneratedImage(url="https://example.com/img.png", local_path=Path("/tmp/img.png"))
FAKE_VIDEO = GeneratedVideo(url="https://example.com/vid.mp4", local_path=Path("/tmp/vid.mp4"))


@pytest.mark.asyncio
async def test_generate_image(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    with patch("xai_imagine.generator.xai_sdk") as mock_xai_sdk, \
         patch("xai_imagine.generator.ImageService") as MockImage:
        mock_xai_sdk.Client.return_value = MagicMock()

        mock_img_svc = AsyncMock()
        mock_img_svc.generate = AsyncMock(return_value=[FAKE_IMAGE])
        MockImage.return_value = mock_img_svc

        async with GrokGenerator(api_key="test-key") as g:
            results = await g.generate_image("a sunset", n=1)

    assert results == [FAKE_IMAGE]
    mock_img_svc.generate.assert_called_once()


@pytest.mark.asyncio
async def test_generate_video(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    with patch("xai_imagine.generator.xai_sdk") as mock_xai_sdk, \
         patch("xai_imagine.generator.VideoService") as MockVideo:
        mock_xai_sdk.Client.return_value = MagicMock()

        mock_vid_svc = AsyncMock()
        mock_vid_svc.generate = AsyncMock(return_value=FAKE_VIDEO)
        MockVideo.return_value = mock_vid_svc

        async with GrokGenerator(api_key="test-key") as g:
            result = await g.generate_video("a waterfall")

    assert result == FAKE_VIDEO
    mock_vid_svc.generate.assert_called_once()


@pytest.mark.asyncio
async def test_batch_edit_videos(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    fake_videos = [
        GeneratedVideo(url=f"https://example.com/v{i}.mp4", local_path=Path(f"/tmp/v{i}.mp4"))
        for i in range(3)
    ]

    with patch("xai_imagine.generator.xai_sdk") as mock_xai_sdk, \
         patch("xai_imagine.generator.VideoService") as MockVideo:
        mock_xai_sdk.Client.return_value = MagicMock()

        mock_vid_svc = AsyncMock()
        mock_vid_svc.edit_from_url = AsyncMock(side_effect=fake_videos)
        MockVideo.return_value = mock_vid_svc

        prompts = ["prompt A", "prompt B", "prompt C"]
        async with GrokGenerator(api_key="test-key") as g:
            results = await g.batch_edit_videos("https://example.com/src.mp4", prompts)

    assert len(results) == 3
    assert mock_vid_svc.edit_from_url.call_count == 3
    for i, prompt in enumerate(prompts):
        call_args = mock_vid_svc.edit_from_url.call_args_list[i]
        assert call_args[0][0] == prompt
        assert call_args[0][1] == "https://example.com/src.mp4"


@pytest.mark.asyncio
async def test_chain_edit_video_merges_prompts(monkeypatch, tmp_path):
    """chain_edit_video: multiple prompts → _merge_prompts called → chunk_edit_video with merged."""
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    src = tmp_path / "source.mp4"
    src.write_bytes(b"\x00" * 10)
    stitched = GeneratedVideo(local_path=tmp_path / "source_stitched.mp4")

    with patch("xai_imagine.generator.xai_sdk") as mock_xai:
        mock_xai.Client.return_value = MagicMock()

        async with GrokGenerator(api_key="test-key") as g:
            g._merge_prompts = MagicMock(return_value="merged prompt")
            g.chunk_edit_video = AsyncMock(return_value=stitched)
            result = await g.chain_edit_video(src, ["add rain", "make it cinematic"])

    assert result == stitched
    g._merge_prompts.assert_called_once_with(["add rain", "make it cinematic"])
    g.chunk_edit_video.assert_called_once_with(src, "merged prompt")


@pytest.mark.asyncio
async def test_chain_edit_video_single_prompt_skips_merge(monkeypatch, tmp_path):
    """chain_edit_video: single prompt skips _merge_prompts and delegates directly."""
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    src = tmp_path / "source.mp4"
    src.write_bytes(b"\x00" * 10)
    stitched = GeneratedVideo(local_path=tmp_path / "source_stitched.mp4")

    with patch("xai_imagine.generator.xai_sdk") as mock_xai:
        mock_xai.Client.return_value = MagicMock()

        async with GrokGenerator(api_key="test-key") as g:
            g._merge_prompts = MagicMock()
            g.chunk_edit_video = AsyncMock(return_value=stitched)
            result = await g.chain_edit_video(src, ["make it cinematic"])

    assert result == stitched
    g._merge_prompts.assert_not_called()
    g.chunk_edit_video.assert_called_once_with(src, "make it cinematic")


@pytest.mark.asyncio
async def test_batch_edit_videos_auto_chunks_long_video(monkeypatch, tmp_path):
    """batch_edit_videos splits a long local video and stitches per prompt."""
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    src = tmp_path / "long.mp4"
    src.write_bytes(b"\x00" * 100)

    chunk_a = tmp_path / "long_chunk000.mp4"
    chunk_b = tmp_path / "long_chunk001.mp4"

    # 2 prompts × 2 chunks = 4 edited results
    edited = [GeneratedVideo(local_path=tmp_path / f"e{i}.mp4") for i in range(4)]
    stitched_paths = [tmp_path / "s0.mp4", tmp_path / "s1.mp4"]

    with (
        patch("xai_imagine.generator.xai_sdk") as mock_xai,
        patch("xai_imagine.generator.VideoService") as MockVid,
        patch("xai_imagine.video_utils.split_video", return_value=[chunk_a, chunk_b]),
        patch("xai_imagine.video_utils.inject_anchor_frames", return_value=[0.0, 0.0]),
        patch("xai_imagine.video_utils.stitch_videos", side_effect=stitched_paths),
    ):
        mock_xai.Client.return_value = MagicMock()
        mock_svc = AsyncMock()
        mock_svc.edit = AsyncMock(side_effect=edited)
        MockVid.return_value = mock_svc

        async with GrokGenerator(api_key="test-key") as g:
            results = await g.batch_edit_videos(src, ["prompt A", "prompt B"])

    assert len(results) == 2
    assert results[0].local_path == stitched_paths[0]
    assert results[1].local_path == stitched_paths[1]
    assert mock_svc.edit.call_count == 4  # 2 prompts × 2 chunks


@pytest.mark.asyncio
async def test_batch_generate_images(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    with patch("xai_imagine.generator.xai_sdk") as mock_xai_sdk, \
         patch("xai_imagine.generator.ImageService") as MockImage:
        mock_xai_sdk.Client.return_value = MagicMock()

        mock_img_svc = AsyncMock()
        mock_img_svc.generate = AsyncMock(return_value=[FAKE_IMAGE])
        MockImage.return_value = mock_img_svc

        async with GrokGenerator(api_key="test-key") as g:
            results = await g.batch_generate_images(["prompt1", "prompt2"])

    assert len(results) == 2
    assert mock_img_svc.generate.call_count == 2


@pytest.mark.asyncio
async def test_chunk_edit_video_cleans_up_edited_files(monkeypatch, tmp_path):
    """chunk_edit_video deletes intermediate per-chunk edited files after stitching."""
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    src = tmp_path / "source.mp4"
    src.write_bytes(b"\x00" * 100)

    chunk_a = tmp_path / "source_chunk000.mp4"
    chunk_b = tmp_path / "source_chunk001.mp4"

    # Create real files so local_path.exists() returns True
    edited_a = tmp_path / "edited_a.mp4"
    edited_b = tmp_path / "edited_b.mp4"
    edited_a.write_bytes(b"\x00" * 10)
    edited_b.write_bytes(b"\x00" * 10)

    edited = [
        GeneratedVideo(local_path=edited_a),
        GeneratedVideo(local_path=edited_b),
    ]
    stitched_out = tmp_path / "source_stitched.mp4"

    with (
        patch("xai_imagine.generator.xai_sdk") as mock_xai,
        patch("xai_imagine.generator.VideoService") as MockVid,
        patch("xai_imagine.video_utils.split_video", return_value=[chunk_a, chunk_b]),
        patch("xai_imagine.video_utils.inject_anchor_frames", return_value=[0.0, 0.0]),
        patch("xai_imagine.video_utils.stitch_videos", return_value=stitched_out),
    ):
        mock_xai.Client.return_value = MagicMock()
        mock_svc = AsyncMock()
        mock_svc.edit = AsyncMock(side_effect=edited)
        MockVid.return_value = mock_svc

        async with GrokGenerator(api_key="test-key") as g:
            result = await g.chunk_edit_video(src, "make it cinematic")

    assert result.local_path == stitched_out
    assert not edited_a.exists(), "intermediate edited file should have been deleted"
    assert not edited_b.exists(), "intermediate edited file should have been deleted"


@pytest.mark.asyncio
async def test_chunk_edit_video_keeps_intermediates(monkeypatch, tmp_path):
    """chunk_edit_video preserves intermediate files when keep_intermediates=True."""
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr("xai_imagine.generator.settings.keep_intermediates", True)

    src = tmp_path / "source.mp4"
    src.write_bytes(b"\x00" * 100)

    chunk_a = tmp_path / "source_chunk000.mp4"
    chunk_b = tmp_path / "source_chunk001.mp4"

    edited_a = tmp_path / "edited_a.mp4"
    edited_b = tmp_path / "edited_b.mp4"
    edited_a.write_bytes(b"\x00" * 10)
    edited_b.write_bytes(b"\x00" * 10)

    edited = [
        GeneratedVideo(local_path=edited_a),
        GeneratedVideo(local_path=edited_b),
    ]
    stitched_out = tmp_path / "source_stitched.mp4"

    with (
        patch("xai_imagine.generator.xai_sdk") as mock_xai,
        patch("xai_imagine.generator.VideoService") as MockVid,
        patch("xai_imagine.video_utils.split_video", return_value=[chunk_a, chunk_b]),
        patch("xai_imagine.video_utils.inject_anchor_frames", return_value=[0.0, 0.0]),
        patch("xai_imagine.video_utils.stitch_videos", return_value=stitched_out),
    ):
        mock_xai.Client.return_value = MagicMock()
        mock_svc = AsyncMock()
        mock_svc.edit = AsyncMock(side_effect=edited)
        MockVid.return_value = mock_svc

        async with GrokGenerator(api_key="test-key") as g:
            result = await g.chunk_edit_video(src, "make it cinematic")

    assert result.local_path == stitched_out
    assert edited_a.exists(), "intermediate edited file should have been kept"
    assert edited_b.exists(), "intermediate edited file should have been kept"


@pytest.mark.asyncio
async def test_batch_edit_videos_keeps_intermediates(monkeypatch, tmp_path):
    """batch_edit_videos preserves intermediate files when keep_intermediates=True."""
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr("xai_imagine.generator.settings.keep_intermediates", True)

    src = tmp_path / "long.mp4"
    src.write_bytes(b"\x00" * 100)

    chunk_a = tmp_path / "long_chunk000.mp4"
    chunk_b = tmp_path / "long_chunk001.mp4"

    edited_a = tmp_path / "e0.mp4"
    edited_b = tmp_path / "e1.mp4"
    edited_a.write_bytes(b"\x00" * 10)
    edited_b.write_bytes(b"\x00" * 10)

    edited = [
        GeneratedVideo(local_path=edited_a),
        GeneratedVideo(local_path=edited_b),
    ]
    stitched_path = tmp_path / "s0.mp4"

    with (
        patch("xai_imagine.generator.xai_sdk") as mock_xai,
        patch("xai_imagine.generator.VideoService") as MockVid,
        patch("xai_imagine.video_utils.split_video", return_value=[chunk_a, chunk_b]),
        patch("xai_imagine.video_utils.inject_anchor_frames", return_value=[0.0, 0.0]),
        patch("xai_imagine.video_utils.stitch_videos", side_effect=[stitched_path]),
    ):
        mock_xai.Client.return_value = MagicMock()
        mock_svc = AsyncMock()
        mock_svc.edit = AsyncMock(side_effect=edited)
        MockVid.return_value = mock_svc

        async with GrokGenerator(api_key="test-key") as g:
            results = await g.batch_edit_videos(src, ["prompt A"])

    assert len(results) == 1
    assert edited_a.exists(), "intermediate edited file should have been kept"
    assert edited_b.exists(), "intermediate edited file should have been kept"
