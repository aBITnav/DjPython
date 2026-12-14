# AGENTS.md — AI Agent Contract for DjPython v2.2

DjPython is an **AI-first audio processing, understanding, embedding, and forensics** platform designed for direct invocation by coding agents and autonomous pipelines.

## Zero-Dependency Multi-Format Execution
All core commands (`analyze`, `forensics`, `embed`, `compare`, `index`, `search`, `understand`, `process`, `convert`, `formats`, `mcp`) run out-of-the-box on Python 3.9+ stdlib across **WAV (PCM + IEEE float), AIFF, MP3, FLAC, M4A/AAC, OGG, OPUS, CAF, and MP4** (using stdlib + auto-detected `ffmpeg` or macOS `afconvert`, with automatic `numpy`/`scipy` acceleration if installed).

## Agent-Safe Structured JSON Commands
- `djpython analyze <file.wav> --agent` → Acoustic insights, loudness (LUFS), pitch F0, key, BPM, VAD segments, quality score.
- `djpython forensics <file.wav> --agent` → 5-pillar authenticity audit (splice timestamps, codec cutoff, digital zero-runs, 50/60 Hz ENF hum continuity, clipping/DC bias, 0–100 score).
- `djpython embed <file.wav>` → 128-dim L2-normalized Mel+MFCC+Delta+Chroma+Spectral embedding vector.
- `djpython compare <a.wav> <b.wav> --agent` → Cosine embedding similarity + Shazam-style constellation fingerprint overlap.
- `djpython diarize <file> --agent` → Offline speaker diarization turns, talk share, F0 pitch & per-speaker synthetic screening.
- `djpython index <dir> -o rag.json --chunk-sec 5` → Timestamped Audio RAG vector index.
- `djpython sign <src> -o <dst> --secret <k>` / `djpython verify <file> --secret <k> --agent` → Tamper-evident DSSS watermarking & verification.
- `djpython audit-dir <dir> --html report.html --agent` → Batch forensic folder triage, duplicate clustering & dashboard export.
- `djpython understand <file> --provider auto` → Acoustic + 8-Pillar Forensics + native Gemini multimodal audio understanding (if `GEMINI_API_KEY` is present).

## Native Stdio MCP Server
Register DjPython in any MCP host (Antigravity, Claude Desktop, Cursor):
```json
{
  "mcpServers": {
    "djpython": {
      "command": "python3",
      "args": ["-m", "djpython", "mcp"]
    }
  }
}
```
Exposed tools (13): `analyze_audio`, `forensics_audit`, `embed_audio`, `compare_audio`, `search_audio_index`, `understand_audio`, `process_audio`, `convert_audio`, `supported_formats`, `diarize_audio`, `sign_audio`, `verify_audio`, `audit_directory`.
