"""Offline split/stitch pipeline tester — no API calls.

Tests the split → stitch mechanism using local video files only, so we can
iterate quickly on crossfade and chunking behaviour without burning API credits.

Usage:
    python scripts/test_stitch.py [VIDEO_PATH] [options]

Options:
    --chunk-duration SECS   Target chunk length (default: 8.0)
    --crossfade SECS        Crossfade overlap for non-original-audio variants (default: 0.5)
    --tolerance SECS        Beat-aligned split: onset search window before target (default: 1.5)
    --original-audio        Also produce original-audio remux variants (no crossfade, audio from source)
    --beat                  Also produce beat-aligned split variants

Default outputs (output/stitch_test_*.mp4):
    naive_no_crossfade      Hard cuts at exact boundaries
    naive_crossfade         Crossfade at exact boundaries

With --beat:
    beat_no_crossfade       Beat-aligned cuts, no crossfade
    beat_crossfade          Beat-aligned cuts + crossfade

With --original-audio:
    naive_original_audio    Hard cuts + original audio remuxed  [recommended]
    beat_original_audio     Beat-aligned cuts + original audio  (requires librosa)

File sizes of silent chunks are printed so you can see the payload reduction.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

from moviepy import VideoFileClip

# Ensure src/ is on the path when running from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from xai_imagine.video_utils import beat_aligned_split_video, mux_audio, split_video, stitch_videos


def _video_duration(path: Path) -> float:
    clip = VideoFileClip(str(path))
    d = clip.duration
    clip.close()
    return d


def _fmt_size(path: Path) -> str:
    mb = path.stat().st_size / 1_048_576
    return f"{mb:.1f} MB"


def _print_chunks(chunks: list[Path], label: str) -> None:
    print(f"\n  {label} ({len(chunks)} chunks):")
    for c in chunks:
        dur = _video_duration(c)
        size = _fmt_size(c) if c.exists() else "?"
        print(f"    {c.name}  {dur:.3f}s  {size}")


def _run(label: str, chunks: list[Path], out: Path, crossfade: float) -> None:
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    _print_chunks(chunks, "chunks")
    t0 = time.time()
    stitch_videos(chunks, out, crossfade_duration=crossfade)
    elapsed = time.time() - t0
    print(f"  Output : {out.name}  {_video_duration(out):.3f}s  {_fmt_size(out)}  ({elapsed:.1f}s)")


def _run_original_audio(label: str, chunks: list[Path], out: Path, audio_src: Path, tmp_dir: Path) -> None:
    """Stitch silent chunks (hard cut) then remux original audio."""
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    _print_chunks(chunks, "silent chunks")
    t0 = time.time()
    silent_out = tmp_dir / ("_silent_" + out.name)
    stitch_videos(chunks, silent_out, crossfade_duration=0.0)
    mux_audio(silent_out, audio_src, out)
    elapsed = time.time() - t0
    print(f"  Output : {out.name}  {_video_duration(out):.3f}s  {_fmt_size(out)}  ({elapsed:.1f}s)")
    print(f"  (audio remuxed from {audio_src.name})")


def main() -> None:
    default_src = (
        Path(__file__).parent.parent
        / "input"
        / "TopShagger_-_Me_if_I_ever_go_ghost_hunting________5y7xy8.mp4"
    )

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", default=str(default_src), help="Source video file")
    parser.add_argument("--chunk-duration", type=float, default=8.0, metavar="SECS")
    parser.add_argument("--crossfade", type=float, default=0.5, metavar="SECS")
    parser.add_argument("--tolerance", type=float, default=1.5, metavar="SECS",
                        help="Beat-aligned: max seconds before target boundary to look for an onset")
    parser.add_argument("--original-audio", action="store_true",
                        help="Produce variants that strip chunk audio and remux the original track post-stitch")
    parser.add_argument("--beat", action="store_true",
                        help="Produce beat-aligned split variants (requires librosa)")
    args = parser.parse_args()

    src = Path(args.video)
    if not src.exists():
        sys.exit(f"Error: file not found: {src}")

    out_dir = Path(__file__).parent.parent / "output"
    out_dir.mkdir(exist_ok=True)

    src_dur = _video_duration(src)
    print(f"\nSource  : {src.name}  {src_dur:.3f}s  {_fmt_size(src)}")
    print(f"Options : chunk={args.chunk_duration}s  crossfade={args.crossfade}s  "
          f"tolerance={args.tolerance}s  original_audio={args.original_audio}  beat={args.beat}")

    with tempfile.TemporaryDirectory() as _tmp:
        tmp = Path(_tmp)

        # ── Naive split (always produced) ────────────────────────────────────
        naive_dir = tmp / "naive"
        naive_dir.mkdir()
        t0 = time.time()
        chunks_naive = split_video(src, args.chunk_duration, tmp_dir=naive_dir)
        print(f"\nNaive split: {len(chunks_naive)} chunks in {time.time()-t0:.1f}s")

        _run("Naive — no crossfade", chunks_naive,
             out_dir / "stitch_test_naive_no_crossfade.mp4", crossfade=0.0)
        _run(f"Naive — crossfade={args.crossfade}s", chunks_naive,
             out_dir / "stitch_test_naive_crossfade.mp4", crossfade=args.crossfade)

        # ── Naive split, silent chunks (original audio) ──────────────────────
        if args.original_audio:
            naive_silent_dir = tmp / "naive_silent"
            naive_silent_dir.mkdir()
            t0 = time.time()
            chunks_naive_silent = split_video(
                src, args.chunk_duration, tmp_dir=naive_silent_dir, strip_audio=True
            )
            print(f"\nNaive split (silent): {len(chunks_naive_silent)} chunks in {time.time()-t0:.1f}s")
            _run_original_audio(
                "Naive — original audio  [recommended]",
                chunks_naive_silent,
                out_dir / "stitch_test_naive_original_audio.mp4",
                audio_src=src,
                tmp_dir=tmp,
            )

        # ── Beat-aligned split ───────────────────────────────────────────────
        if args.beat or args.original_audio:
            beat_dir = tmp / "beat"
            beat_dir.mkdir()
            t0 = time.time()
            chunks_beat = beat_aligned_split_video(
                src, args.chunk_duration, tolerance=args.tolerance, tmp_dir=beat_dir
            )
            print(f"\nBeat-aligned split: {len(chunks_beat)} chunks in {time.time()-t0:.1f}s")

            if args.beat:
                _run("Beat-aligned — no crossfade", chunks_beat,
                     out_dir / "stitch_test_beat_no_crossfade.mp4", crossfade=0.0)
                _run(f"Beat-aligned — crossfade={args.crossfade}s", chunks_beat,
                     out_dir / "stitch_test_beat_crossfade.mp4", crossfade=args.crossfade)

            if args.original_audio:
                beat_silent_dir = tmp / "beat_silent"
                beat_silent_dir.mkdir()
                t0 = time.time()
                chunks_beat_silent = beat_aligned_split_video(
                    src, args.chunk_duration, tolerance=args.tolerance,
                    tmp_dir=beat_silent_dir, strip_audio=True,
                )
                print(f"\nBeat-aligned split (silent): {len(chunks_beat_silent)} chunks in {time.time()-t0:.1f}s")
                _run_original_audio(
                    f"Beat-aligned — original audio  tolerance={args.tolerance}s",
                    chunks_beat_silent,
                    out_dir / "stitch_test_beat_original_audio.mp4",
                    audio_src=src,
                    tmp_dir=tmp,
                )

    print(f"\n{'═'*60}")
    print("  All outputs written to output/")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
