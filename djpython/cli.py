"""Command-line interface for DjPython."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from djpython import __version__
from djpython.mixer import fade, gain, get_info, mix_tracks


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="djpython",
        description="Vectorized WAV audio mixing, gain, fade, and inspection CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # mix subcommand
    mix_parser = subparsers.add_parser(
        "mix",
        help="Mix two or more WAV files into a single output file.",
    )
    mix_parser.add_argument(
        "sources",
        nargs="+",
        help="Two or more input WAV file paths.",
    )
    mix_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output WAV file path.",
    )
    mix_gain_group = mix_parser.add_mutually_exclusive_group()
    mix_gain_group.add_argument(
        "--amp",
        type=float,
        default=None,
        help="Linear gain applied to secondary track(s) (default: 1.0).",
    )
    mix_gain_group.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Per-track linear weights matching the number of input files.",
    )
    mix_parser.add_argument(
        "--freq",
        type=float,
        default=1.0,
        help="Output sample-rate multiplier for tempo/pitch scaling (default: 1.0).",
    )
    mix_parser.add_argument(
        "--mode",
        choices=("pad", "truncate"),
        default="pad",
        help="How to align tracks of different durations (default: pad).",
    )
    mix_parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable automatic peak normalization when sum exceeds full scale.",
    )
    mix_parser.add_argument(
        "--fade-in",
        type=float,
        default=0.0,
        help="Fade-in duration in seconds (default: 0.0).",
    )
    mix_parser.add_argument(
        "--fade-out",
        type=float,
        default=0.0,
        help="Fade-out duration in seconds (default: 0.0).",
    )
    mix_parser.add_argument(
        "--target-sr",
        type=int,
        default=None,
        help="Optional target sample rate in Hz to resample all inputs to.",
    )

    # gain / loud subcommand
    gain_parser = subparsers.add_parser(
        "gain",
        aliases=["loud"],
        help="Scale the volume of a WAV file by a linear factor or dB offset.",
    )
    gain_parser.add_argument("source", help="Input WAV file path.")
    gain_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output WAV file path.",
    )
    level_group = gain_parser.add_mutually_exclusive_group()
    level_group.add_argument(
        "--amp",
        type=float,
        default=None,
        help="Linear amplitude multiplier (e.g., 1.5 or 0.5).",
    )
    level_group.add_argument(
        "--db",
        type=float,
        default=None,
        help="Gain adjustment in decibels (e.g., 3.0 or -6.0).",
    )
    gain_parser.add_argument(
        "--normalize",
        action="store_true",
        help="Peak-normalize output to 0.99 full scale after gain adjustment.",
    )

    # fade subcommand
    fade_parser = subparsers.add_parser(
        "fade",
        help="Apply fade-in and/or fade-out envelopes to a WAV file.",
    )
    fade_parser.add_argument("source", help="Input WAV file path.")
    fade_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output WAV file path.",
    )
    fade_parser.add_argument(
        "--fade-in",
        type=float,
        default=0.0,
        help="Fade-in duration in seconds (default: 0.0).",
    )
    fade_parser.add_argument(
        "--fade-out",
        type=float,
        default=0.0,
        help="Fade-out duration in seconds (default: 0.0).",
    )
    fade_parser.add_argument(
        "--curve",
        choices=("linear", "cosine", "exponential"),
        default="linear",
        help="Fade envelope shape (default: linear).",
    )

    # info subcommand
    info_parser = subparsers.add_parser(
        "info",
        help="Display metadata and signal statistics for a WAV file.",
    )
    info_parser.add_argument("source", help="Input WAV file path.")
    info_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output metadata as JSON.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``djpython`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "mix":
            if len(args.sources) < 2:
                parser.error("mix requires at least two input WAV files.")
            weights: list[float] | None = args.weights
            if weights is None and args.amp is not None:
                weights = [1.0] + [args.amp] * (len(args.sources) - 1)
            sr, mixed = mix_tracks(
                args.sources,
                dest=args.output,
                weights=weights,
                freq=args.freq,
                normalize=not args.no_normalize,
                length_mode=args.mode,
                fade_in=args.fade_in,
                fade_out=args.fade_out,
                target_sr=args.target_sr,
            )
            duration = mixed.shape[0] / sr if sr > 0 else 0.0
            print(f"Wrote mixed audio to {args.output} ({sr} Hz, {duration:.2f}s)")
            return 0

        if args.command in ("gain", "loud"):
            sr, processed = gain(
                args.source,
                dest=args.output,
                amp=args.amp,
                db=args.db,
                normalize=args.normalize,
            )
            duration = processed.shape[0] / sr if sr > 0 else 0.0
            print(f"Wrote gain-adjusted audio to {args.output} ({sr} Hz, {duration:.2f}s)")
            return 0

        if args.command == "fade":
            sr, faded = fade(
                args.source,
                dest=args.output,
                fade_in=args.fade_in,
                fade_out=args.fade_out,
                curve=args.curve,
            )
            duration = faded.shape[0] / sr if sr > 0 else 0.0
            print(f"Wrote faded audio to {args.output} ({sr} Hz, {duration:.2f}s)")
            return 0

        if args.command == "info":
            info = get_info(args.source)
            if args.as_json:
                print(json.dumps(info.to_dict(), indent=2))
            else:
                print(f"File:        {info.path}")
                print(f"Sample Rate: {info.sample_rate} Hz")
                print(f"Channels:    {info.channels}")
                print(f"Frames:      {info.num_frames}")
                print(f"Duration:    {info.duration_seconds:.3f} s")
                print(f"Sample Type: {info.dtype}")
                print(f"Peak Level:  {info.peak:.4f}")
                print(f"RMS Level:   {info.rms:.4f}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
