"""AI-First Command-Line Interface for DjPython v2.0."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from djpython import __version__
from djpython.ai_providers import understand_audio
from djpython.dsp import (
    available_decoders,
    highpass_filter,
    load_audio,
    lowpass_filter,
    normalize_lufs_approx,
    save_audio,
    trim_silence,
)
from djpython.embeddings import AudioVectorIndex, compare_audio, embed_audio
from djpython.forensics import audit_audio
from djpython.insights import analyze_audio
from djpython.mcp_server import serve_stdio


def _require_mixer():
    try:
        from djpython import mixer
        return mixer
    except ImportError as exc:
        raise RuntimeError(
            "This DSP mixing subcommand requires NumPy & SciPy: pip install 'djpython[fast]'"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the unified DjPython v2.0 CLI parser."""
    parser = argparse.ArgumentParser(
        prog="djpython",
        description=(
            "DjPython v2.0 — AI-First Audio Processing, Acoustic Insights, "
            "Embeddings, Forensics & MCP Toolkit."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # ---- AI-First v2.0 Subcommands ----
    p_an = sub.add_parser("analyze", help="Extract acoustic insights, loudness, key, BPM & quality score.")
    p_an.add_argument("source", help="Input WAV path.")
    p_an.add_argument("--json", "--agent", action="store_true", dest="as_json", help="Emit JSON envelope.")

    p_for = sub.add_parser("forensics", help="Run 5-pillar audio forensics & authenticity audit.")
    p_for.add_argument("source", help="Input WAV path.")
    p_for.add_argument("--json", "--agent", action="store_true", dest="as_json", help="Emit JSON report.")
    p_for.add_argument("--markdown", action="store_true", help="Emit Markdown forensic report.")

    p_emb = sub.add_parser("embed", help="Compute 128-dim L2-normalized acoustic embedding.")
    p_emb.add_argument("source", help="Input WAV path.")
    p_emb.add_argument("--json", "--agent", action="store_true", dest="as_json", default=True)

    p_cmp = sub.add_parser("compare", help="Compare two WAV files via embeddings + constellation fingerprints.")
    p_cmp.add_argument("file_a", help="First WAV path.")
    p_cmp.add_argument("file_b", help="Second WAV path.")
    p_cmp.add_argument("--json", "--agent", action="store_true", dest="as_json", help="Emit JSON.")

    p_idx = sub.add_parser("index", help="Build a persistent AudioVectorIndex JSON from a folder of WAV files.")
    p_idx.add_argument("directory", help="Directory containing WAV files.")
    p_idx.add_argument("-o", "--output", required=True, help="Output index JSON path.")

    p_srch = sub.add_parser("search", help="Search an AudioVectorIndex for top-K acoustically similar WAVs.")
    p_srch.add_argument("index_path", help="Saved AudioVectorIndex JSON path.")
    p_srch.add_argument("query", help="Query WAV path.")
    p_srch.add_argument("-k", "--top-k", type=int, default=5, help="Number of results (default: 5).")
    p_srch.add_argument("--json", "--agent", action="store_true", dest="as_json", help="Emit JSON.")

    p_und = sub.add_parser("understand", help="Full AI understanding (Acoustic + Forensics + optional Gemini LLM).")
    p_und.add_argument("source", help="Input audio path.")
    p_und.add_argument("--prompt", default=None, help="Custom multimodal prompt for Gemini.")
    p_und.add_argument("--provider", choices=("auto", "local", "gemini"), default="auto")
    p_und.add_argument("--model", default="gemini-2.5-flash")

    p_proc = sub.add_parser("process", help="Zero-dependency audio cleanup (EQ, silence trim, LUFS normalize) for any format.")
    p_proc.add_argument("source", help="Input audio path (WAV, MP3, FLAC, M4A, OGG, AIFF, CAF...).")
    p_proc.add_argument("-o", "--output", required=True, help="Output audio path (.wav, .m4a, .flac, .mp3, .aiff, .caf...).")
    p_proc.add_argument("--highpass", type=float, default=None, help="High-pass cutoff Hz (e.g. 80).")
    p_proc.add_argument("--lowpass", type=float, default=None, help="Low-pass cutoff Hz (e.g. 8000).")
    p_proc.add_argument("--trim-db", type=float, default=None, help="Trim silence below dBFS (e.g. -40).")
    p_proc.add_argument("--lufs", type=float, default=None, help="Normalize approximate LUFS (e.g. -16).")

    p_conv = sub.add_parser("convert", help="Convert audio between formats (WAV, M4A, FLAC, AIFF, CAF, MP3, OGG, OPUS).")
    p_conv.add_argument("source", help="Input audio file path.")
    p_conv.add_argument("-o", "--output", required=True, help="Target output audio file path.")

    p_fmt = sub.add_parser("formats", help="Show supported audio formats and active decoders on this machine.")
    p_fmt.add_argument("--json", "--agent", action="store_true", dest="as_json", help="Emit JSON.")

    sub.add_parser("mcp", help="Run DjPython stdio MCP Server for AI coding agents.")

    # ---- Backward-Compatible v0.1 Mixer & Inspection Subcommands ----
    mix_p = sub.add_parser("mix", help="Mix two or more WAV files into a single output file.")
    mix_p.add_argument("sources", nargs="+", help="Two or more input WAV files.")
    mix_p.add_argument("-o", "--output", required=True)
    mg = mix_p.add_mutually_exclusive_group()
    mg.add_argument("--amp", type=float, default=None)
    mg.add_argument("--weights", type=float, nargs="+", default=None)
    mix_p.add_argument("--freq", type=float, default=1.0)
    mix_p.add_argument("--mode", choices=("pad", "truncate"), default="pad")
    mix_p.add_argument("--no-normalize", action="store_true")
    mix_p.add_argument("--fade-in", type=float, default=0.0)
    mix_p.add_argument("--fade-out", type=float, default=0.0)
    mix_p.add_argument("--target-sr", type=int, default=None)

    gain_p = sub.add_parser("gain", aliases=["loud"], help="Scale volume by linear amp or dB.")
    gain_p.add_argument("source")
    gain_p.add_argument("-o", "--output", required=True)
    lg = gain_p.add_mutually_exclusive_group()
    lg.add_argument("--amp", type=float, default=None)
    lg.add_argument("--db", type=float, default=None)
    gain_p.add_argument("--normalize", action="store_true")

    fade_p = sub.add_parser("fade", help="Apply fade-in / fade-out envelope.")
    fade_p.add_argument("source")
    fade_p.add_argument("-o", "--output", required=True)
    fade_p.add_argument("--fade-in", type=float, default=0.0)
    fade_p.add_argument("--fade-out", type=float, default=0.0)
    fade_p.add_argument("--curve", choices=("linear", "cosine", "exponential"), default="linear")

    info_p = sub.add_parser("info", help="Display WAV metadata and signal statistics.")
    info_p.add_argument("source")
    info_p.add_argument("--json", "--agent", action="store_true", dest="as_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``djpython`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "mcp":
            return serve_stdio()

        if args.command == "analyze":
            ins = analyze_audio(args.source)
            if args.as_json:
                print(json.dumps(ins.to_dict(), indent=2))
            else:
                print(f"File:         {ins.path}")
                print(f"Content Type: {ins.content_type} (Quality: {ins.quality_score}/100)")
                print(f"Duration:     {ins.duration_seconds:.2f}s @ {ins.sample_rate} Hz ({ins.channels} ch)")
                print(f"Loudness:     {ins.loudness_lufs_approx:.1f} LUFS | Peak {ins.peak_db:.1f} dBFS | Crest {ins.crest_factor_db:.1f} dB")
                print(f"Pitch / Key:  F0={ins.dominant_pitch_hz:.1f} Hz | Key={ins.estimated_key} | Tempo={ins.estimated_bpm:.1f} BPM")
                print("Key Insights:")
                for b in ins.key_insights:
                    print(f"  • {b}")
            return 0

        if args.command == "forensics":
            rep = audit_audio(args.source)
            if args.as_json:
                print(json.dumps(rep.to_dict(), indent=2))
            elif args.markdown:
                print(rep.to_markdown())
            else:
                print(rep.to_markdown())
            return 0

        if args.command == "embed":
            emb = embed_audio(args.source)
            print(json.dumps(emb.to_dict(), indent=2))
            return 0

        if args.command == "compare":
            res = compare_audio(args.file_a, args.file_b)
            if args.as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Embedding Cosine Similarity:  {res['embedding_cosine_similarity']:.4f}")
                print(f"Fingerprint Overlap:          {res['fingerprint_jaccard_similarity']:.4f}")
                print(f"Relationship:                 {res['relationship']}")
            return 0

        if args.command == "index":
            idx = AudioVectorIndex()
            n = idx.add_directory(args.directory)
            out = idx.save(args.output)
            print(f"Indexed {n} WAV file(s) -> {out}")
            return 0

        if args.command == "search":
            idx = AudioVectorIndex.load(args.index_path)
            hits = idx.search(args.query, top_k=args.top_k)
            if args.as_json:
                print(json.dumps({"query": args.query, "matches": hits}, indent=2))
            else:
                for rank, h in enumerate(hits, 1):
                    print(f"{rank}. {h['id']}  (sim={h['similarity']:.4f}, {h['duration_seconds']:.2f}s)")
            return 0

        if args.command == "understand":
            res = understand_audio(
                args.source,
                prompt=args.prompt,
                provider=args.provider,
                model=args.model,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "formats":
            info = available_decoders()
            if args.as_json:
                print(json.dumps(info, indent=2))
            else:
                print("Supported Extensions:", " ".join(info["supported_extensions"]))
                print("Native Stdlib:       ", ", ".join(info["native_stdlib"]))
                print("System Backends:     ", info["system_backends"])
                print("Python Backends:     ", info["python_backends"])
            return 0

        if args.command == "convert":
            buf = load_audio(args.source)
            out = save_audio(args.output, buf)
            print(f"Converted {args.source} ({buf.source_format}) -> {out} ({buf.sample_rate} Hz, {buf.duration:.2f}s)")
            return 0

        if args.command == "process":
            buf = load_audio(args.source)
            samples = list(buf.samples)
            if args.highpass:
                samples = highpass_filter(samples, buf.sample_rate, args.highpass)
            if args.lowpass:
                samples = lowpass_filter(samples, buf.sample_rate, args.lowpass)
            if args.trim_db is not None:
                samples = trim_silence(samples, buf.sample_rate, threshold_db=args.trim_db)
            if args.lufs is not None:
                samples = normalize_lufs_approx(samples, target_lufs=args.lufs)
            out = save_audio(args.output, samples, buf.sample_rate)
            print(f"Wrote processed audio to {out} ({buf.sample_rate} Hz, {len(samples)/buf.sample_rate:.2f}s)")
            return 0

        if args.command == "info":
            buf = load_audio(args.source)
            peak = max((abs(v) for v in buf.samples), default=0.0)
            rms = (sum(v * v for v in buf.samples) / max(1, len(buf.samples))) ** 0.5
            info = {
                "path": buf.path,
                "source_format": buf.source_format,
                "decoder_used": buf.decoder_used,
                "sample_rate": buf.sample_rate,
                "channels": buf.channels,
                "num_frames": buf.num_frames,
                "duration_seconds": round(buf.duration, 4),
                "dtype": f"pcm{buf.sample_width * 8}",
                "peak": round(peak, 4),
                "rms": round(rms, 4),
            }
            if args.as_json:
                print(json.dumps(info, indent=2))
            else:
                for k, v in info.items():
                    print(f"{k}: {v}")
            return 0

        if args.command == "mix":
            mixer = _require_mixer()
            if len(args.sources) < 2:
                parser.error("mix requires at least two input WAV files.")
            weights = args.weights
            if weights is None and args.amp is not None:
                weights = [1.0] + [args.amp] * (len(args.sources) - 1)
            sr, mixed = mixer.mix_tracks(
                args.sources, dest=args.output, weights=weights, freq=args.freq,
                normalize=not args.no_normalize, length_mode=args.mode,
                fade_in=args.fade_in, fade_out=args.fade_out, target_sr=args.target_sr,
            )
            print(f"Wrote mixed audio to {args.output} ({sr} Hz, {mixed.shape[0]/sr:.2f}s)")
            return 0

        if args.command in ("gain", "loud"):
            mixer = _require_mixer()
            sr, proc = mixer.gain(args.source, dest=args.output, amp=args.amp, db=args.db, normalize=args.normalize)
            print(f"Wrote gain-adjusted audio to {args.output} ({sr} Hz, {proc.shape[0]/sr:.2f}s)")
            return 0

        if args.command == "fade":
            mixer = _require_mixer()
            sr, faded = mixer.fade(args.source, dest=args.output, fade_in=args.fade_in, fade_out=args.fade_out, curve=args.curve)
            print(f"Wrote faded audio to {args.output} ({sr} Hz, {faded.shape[0]/sr:.2f}s)")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
