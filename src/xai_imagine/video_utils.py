import tempfile
from pathlib import Path

import numpy as np
from moviepy import ImageClip, VideoFileClip, concatenate_videoclips
from moviepy.audio.fx.AudioFadeIn import AudioFadeIn
from moviepy.audio.fx.AudioFadeOut import AudioFadeOut
from moviepy.video.fx.CrossFadeIn import CrossFadeIn
from moviepy.video.fx.CrossFadeOut import CrossFadeOut


def split_video(
    path: Path,
    max_duration: float = 8.0,
    tmp_dir: Path | None = None,
    strip_audio: bool = False,
) -> list[Path]:
    """Split *path* into chunks of at most *max_duration* seconds.

    Returns ``[path]`` unchanged when the clip fits within *max_duration*.
    Chunk files are written to *tmp_dir* if provided, otherwise next to the source.

    When *strip_audio* is ``True`` the chunks are written without an audio track,
    reducing file size for API payloads. Use ``mux_audio`` to restore audio after
    processing.
    """
    clip = VideoFileClip(str(path))
    try:
        duration = clip.duration
        if duration <= max_duration:
            return [path]

        out_dir = tmp_dir if tmp_dir is not None else path.parent
        chunks: list[Path] = []
        start = 0.0
        index = 0
        while start < duration:
            end = min(start + max_duration, duration)
            chunk_path = out_dir / f"{path.stem}_chunk{index:03d}.mp4"
            sub = clip.subclipped(start, end)
            if strip_audio:
                sub = sub.without_audio()
            sub.write_videofile(str(chunk_path), logger=None)
            chunks.append(chunk_path)
            start = end
            index += 1
        return chunks
    finally:
        clip.close()


def beat_aligned_split_video(
    path: Path,
    max_duration: float = 8.0,
    tolerance: float = 1.5,
    tmp_dir: Path | None = None,
    strip_audio: bool = False,
) -> list[Path]:
    """Split *path* into chunks, aligning each cut to an audio onset near the target boundary.

    For each target cut point (max_duration, 2×max_duration, …), the nearest onset within
    *tolerance* seconds *before* the target is used as the actual cut. This places seams at
    transient spikes (kicks, snares, beats) where the ear is already processing a sudden change,
    making crossfade artefacts perceptually inaudible. Falls back to the exact target when no
    onset lands in the tolerance window.

    Each resulting chunk is at most ``max_duration + tolerance`` seconds long.
    Returns ``[path]`` unchanged when the clip fits within *max_duration*.

    When *strip_audio* is ``True`` the chunks are written without an audio track.
    Onset detection still uses the full audio — only the written files are silent.

    Requires ``librosa``: ``pip install "xai-imagine[beat]"``.
    """
    try:
        import librosa
    except ImportError:
        raise ImportError(
            "beat_aligned_split_video requires librosa: "
            'pip install "xai-imagine[beat]"'
        ) from None

    clip = VideoFileClip(str(path))
    try:
        duration = clip.duration
        if duration <= max_duration:
            return [path]

        out_dir = tmp_dir if tmp_dir is not None else path.parent

        # Extract audio to a temp wav so librosa can read it
        onset_times: np.ndarray = np.array([])
        if clip.audio is not None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                audio_path = Path(f.name)
            try:
                clip.audio.write_audiofile(str(audio_path), logger=None)
                y, sr = librosa.load(str(audio_path), mono=True)
                onset_times = librosa.onset.onset_detect(y=y, sr=sr, units="time")
            finally:
                audio_path.unlink(missing_ok=True)

        # Build beat-aligned cut points.
        # Each target advances from the previous cut, so no chunk exceeds max_duration + tolerance.
        cut_points: list[float] = []
        target = max_duration
        while target < duration:
            candidates = onset_times[(onset_times >= target - tolerance) & (onset_times <= target)]
            cut = float(candidates[np.argmax(candidates)]) if len(candidates) > 0 else target
            cut_points.append(cut)
            target = cut + max_duration

        # Slice and write chunks
        chunks: list[Path] = []
        boundaries = list(zip([0.0] + cut_points, cut_points + [duration]))
        for index, (start, end) in enumerate(boundaries):
            chunk_path = out_dir / f"{path.stem}_chunk{index:03d}.mp4"
            sub = clip.subclipped(start, end)
            if strip_audio:
                sub = sub.without_audio()
            sub.write_videofile(str(chunk_path), logger=None)
            chunks.append(chunk_path)
        return chunks
    finally:
        clip.close()


def inject_anchor_frames(chunk_paths: list[Path]) -> list[float]:
    """Prepend the last frame of chunk[i-1] to chunk[i] for i > 0, overwriting in place.

    Returns anchor_durations[i] = duration (seconds) of the prepended frame (0.0 for i=0).
    Processes chunks in order; since we only prepend (not append), the last frame of
    chunk[i] is unchanged when chunk[i+1] is processed.
    """
    anchor_durations = [0.0]
    for i in range(1, len(chunk_paths)):
        prev = VideoFileClip(str(chunk_paths[i - 1]))
        try:
            fps = prev.fps or 30.0
            last_frame: np.ndarray = prev.get_frame(prev.duration - 1 / fps)
            anchor_dur = 1.0 / fps
        finally:
            prev.close()

        curr = VideoFileClip(str(chunk_paths[i]))
        tmp_out = chunk_paths[i].with_name(chunk_paths[i].stem + "_inj.mp4")
        try:
            anchor_clip = ImageClip(last_frame).with_duration(anchor_dur).with_fps(curr.fps or fps)
            modified = concatenate_videoclips([anchor_clip, curr])
            modified.write_videofile(str(tmp_out), logger=None)
        finally:
            curr.close()
        tmp_out.replace(chunk_paths[i])  # rename after reader is closed to avoid read/write collision

        anchor_durations.append(anchor_dur)
    return anchor_durations


def trim_clip_start(path: Path, duration: float, output_path: Path) -> Path:
    """Trim *duration* seconds from the start of *path*, write to *output_path*."""
    clip = VideoFileClip(str(path))
    try:
        trimmed = clip.subclipped(duration, clip.duration)
        trimmed.write_videofile(str(output_path), logger=None)
        return output_path
    finally:
        clip.close()


def mux_audio(video_path: Path, audio_source: Path, output_path: Path) -> Path:
    """Replace the audio track of *video_path* with the audio from *audio_source*.

    The video stream is stream-copied (no re-encode). Audio is copied as-is when the
    codec is compatible with MP4; otherwise it is transcoded to AAC. ``-shortest`` trims
    the longer stream so duration mismatches (e.g. from crossfade) are handled silently.

    *audio_source* may be any file that ffmpeg can read — a WAV, an MP4 with audio, etc.
    """
    import subprocess

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    except ImportError:
        ffmpeg = "ffmpeg"

    result = subprocess.run(
        [
            ffmpeg, "-y",
            "-i", str(video_path),
            "-i", str(audio_source),
            "-c:v", "copy",
            "-c:a", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            str(output_path),
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        # AAC copy may fail if source is not AAC — retry with transcode
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(video_path),
                "-i", str(audio_source),
                "-c:v", "copy",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-shortest",
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )
    return output_path


def stitch_videos(paths: list[Path], output_path: Path, crossfade_duration: float = 0.0) -> Path:
    """Concatenate *paths* in order and write to *output_path*.

    When *crossfade_duration* > 0, applies CrossFadeIn/CrossFadeOut effects between clips.
    AudioFadeIn/AudioFadeOut are applied alongside the visual fades so both tracks duck during
    the overlap instead of playing at full volume simultaneously. Clips without audio are
    unaffected — MoviePy's @audio_video_effect decorator returns them unchanged.

    # TODO: crossfade alignment is imprecise when chunks were edited with injected anchor frames.
    # The anchor frame (one source frame prepended to each chunk for visual continuity) is trimmed
    # before stitching, but the edited model may have blended it into the first few frames of the
    # output, so the effective overlap point drifts relative to the crossfade window. Fix ideas:
    #   - Measure the actual motion/colour delta between the last frame of chunk[i] and the first
    #     frame of chunk[i+1] after editing, and use that to auto-calibrate the crossfade offset.
    #   - Expose a per-seam trim_extra parameter so callers can compensate for model blending.
    #   - Switch from CrossFadeIn/Out to a frame-level blend that respects the anchor duration.
    """
    clips = [VideoFileClip(str(p)) for p in paths]
    try:
        if crossfade_duration > 0 and len(clips) > 1:
            faded = []
            for i, clip in enumerate(clips):
                effects = []
                if i > 0:
                    effects.append(CrossFadeIn(crossfade_duration))
                    effects.append(AudioFadeIn(crossfade_duration))
                if i < len(clips) - 1:
                    effects.append(CrossFadeOut(crossfade_duration))
                    effects.append(AudioFadeOut(crossfade_duration))
                faded.append(clip.with_effects(effects) if effects else clip)
            final = concatenate_videoclips(faded, method="compose", padding=-crossfade_duration)
        else:
            final = concatenate_videoclips(clips)
        final.write_videofile(str(output_path), logger=None)
        return output_path
    finally:
        for c in clips:
            c.close()
