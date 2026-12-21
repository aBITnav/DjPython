# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Zero-Dependency Stdio MCP (Model Context Protocol) Server for DjPython.

Exposes DjPython's audio processing, acoustic insights, embeddings, vector
search, fingerprinting, audio forensics, and AI understanding tools directly to
AI coding agents (Antigravity, Claude Desktop, Cursor, Gemini CLI) over JSON-RPC 2.0.

Usage:
    djpython mcp
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

from djpython.ai_providers import understand_audio
from djpython.batch import audit_directory
from djpython.diarization import diarize_audio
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
from djpython.watermark import sign_audio, verify_audio

PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "analyze_audio",
        "description": "Extract rich acoustic insights (LUFS loudness, pitch F0, key, BPM, spectral centroid/flatness, VAD segments, quality score & plain-English summary) from a WAV file.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to WAV file."}},
            "required": ["path"],
        },
    },
    {
        "name": "forensics_audit",
        "description": "Run 5-pillar audio forensics & authenticity audit (splice/noise-floor discontinuities, lossy codec brick-wall cutoff, digital zero-runs/synthetic artifacts, 50/60 Hz ENF hum continuity, clipping/DC bias).",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to WAV file."}},
            "required": ["path"],
        },
    },
    {
        "name": "embed_audio",
        "description": "Generate a 128-dim L2-normalized acoustic embedding vector (Mel+MFCC+Delta+Chroma+Spectral) for semantic/acoustic similarity search.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to WAV file."}},
            "required": ["path"],
        },
    },
    {
        "name": "compare_audio",
        "description": "Compare two WAV files via 128-dim embedding cosine similarity and Shazam-style spectral landmark fingerprinting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path_a": {"type": "string"},
                "path_b": {"type": "string"},
            },
            "required": ["path_a", "path_b"],
        },
    },
    {
        "name": "search_audio_index",
        "description": "Search a saved DjPython AudioVectorIndex JSON file for top-K acoustically similar WAV files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "index_path": {"type": "string"},
                "query_path": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["index_path", "query_path"],
        },
    },
    {
        "name": "understand_audio",
        "description": "AI-first full audio understanding combining acoustic insights, forensic audit, and Gemini multimodal LLM analysis (when GEMINI_API_KEY is set).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "prompt": {"type": "string"},
                "provider": {"type": "string", "enum": ["auto", "local", "gemini"], "default": "auto"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "process_audio",
        "description": "Clean and process any supported audio file (WAV, MP3, FLAC, M4A, AAC, OGG, OPUS, AIFF, CAF) with optional high-pass rumble removal, low-pass filter, silence trimming, and LUFS loudness normalization.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "output": {"type": "string"},
                "highpass_hz": {"type": "number"},
                "lowpass_hz": {"type": "number"},
                "trim_silence_db": {"type": "number"},
                "target_lufs": {"type": "number"},
            },
            "required": ["source", "output"],
        },
    },
    {
        "name": "convert_audio",
        "description": "Convert an audio file between supported formats (WAV, M4A, FLAC, AIFF, CAF, MP3, OGG, OPUS).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "output": {"type": "string"},
            },
            "required": ["source", "output"],
        },
    },
    {
        "name": "supported_formats",
        "description": "List supported audio file extensions and active local decoders/encoders on this machine.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "diarize_audio",
        "description": "Run zero-dependency offline speaker diarization (timestamped speaker turns, talk share, F0 pitch, and per-speaker synthetic/forensic screening).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "max_speakers": {"type": "integer", "default": 4},
                "num_speakers": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "sign_audio",
        "description": "Embed an imperceptible tamper-evident DSSS cryptographic watermark carrying a keyed perceptual content digest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "output": {"type": "string"},
                "secret": {"type": "string", "default": ""},
                "issuer": {"type": "string", "default": "djpython"},
            },
            "required": ["source", "output"],
        },
    },
    {
        "name": "verify_audio",
        "description": "Verify a DjPython tamper-evident audio watermark and detect whether audio was edited/tampered after signing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "secret": {"type": "string", "default": ""},
                "issuer": {"type": "string", "default": "djpython"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "audit_directory",
        "description": "Batch forensic folder triage across mixed-format audio files: ranks HIGH->LOW risk, flags cross-file near-duplicates, and optionally exports HTML/Markdown dashboards.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string"},
                "output_html": {"type": "string"},
                "output_markdown": {"type": "string"},
            },
            "required": ["directory"],
        },
    },
]


def dispatch_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a DjPython MCP tool and return a JSON-serializable payload."""
    if name == "analyze_audio":
        return analyze_audio(args["path"]).to_dict()
    if name == "forensics_audit":
        return audit_audio(args["path"]).to_dict()
    if name == "embed_audio":
        return embed_audio(args["path"]).to_dict()
    if name == "compare_audio":
        return compare_audio(args["path_a"], args["path_b"])
    if name == "search_audio_index":
        idx = AudioVectorIndex.load(args["index_path"])
        return {"matches": idx.search(args["query_path"], top_k=int(args.get("top_k", 5)))}
    if name == "understand_audio":
        return understand_audio(
            args["path"],
            prompt=args.get("prompt"),
            provider=args.get("provider", "auto"),
        )
    if name == "process_audio":
        buf = load_audio(args["source"])
        samples = list(buf.samples)
        if args.get("highpass_hz"):
            samples = highpass_filter(samples, buf.sample_rate, float(args["highpass_hz"]))
        if args.get("lowpass_hz"):
            samples = lowpass_filter(samples, buf.sample_rate, float(args["lowpass_hz"]))
        if args.get("trim_silence_db") is not None:
            samples = trim_silence(samples, buf.sample_rate, threshold_db=float(args["trim_silence_db"]))
        if args.get("target_lufs") is not None:
            samples = normalize_lufs_approx(samples, target_lufs=float(args["target_lufs"]))
        out_path = save_audio(args["output"], samples, buf.sample_rate)
        return {"output": out_path, "sample_rate": buf.sample_rate, "frames": len(samples)}
    if name == "convert_audio":
        buf = load_audio(args["source"])
        out_path = save_audio(args["output"], buf)
        return {
            "output": out_path,
            "source_format": buf.source_format,
            "sample_rate": buf.sample_rate,
            "duration_seconds": round(buf.duration, 4),
        }
    if name == "supported_formats":
        return available_decoders()
    if name == "diarize_audio":
        return diarize_audio(
            args["path"],
            max_speakers=int(args.get("max_speakers", 4)),
            num_speakers=int(args["num_speakers"]) if args.get("num_speakers") is not None else None,
        ).to_dict()
    if name == "sign_audio":
        return sign_audio(
            args["source"],
            args["output"],
            secret=str(args.get("secret", "")),
            issuer=str(args.get("issuer", "djpython")),
        ).to_dict()
    if name == "verify_audio":
        return verify_audio(
            args["path"],
            secret=str(args.get("secret", "")),
            issuer=str(args.get("issuer", "djpython")),
        ).to_dict()
    if name == "audit_directory":
        return audit_directory(
            args["directory"],
            output_html=args.get("output_html"),
            output_markdown=args.get("output_markdown"),
        ).to_dict()
    raise ValueError(f"Unknown MCP tool: {name}")


def handle_rpc_request(req: Dict[str, Any]) -> Dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "djpython-mcp", "version": "2.2.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            data = dispatch_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    """Run blocking line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_rpc_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
    return 0
