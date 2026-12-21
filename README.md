# DjPython v2.2 — AI-First Multi-Format Audio Intelligence, Diarization, RAG, Watermarking & 8-Pillar Forensics

<p align="center">
  <a href="https://eabhisoft.github.io/DjPython/">
    <img src="https://img.shields.io/badge/Launch%20Live%20Forensics%20Studio-GitHub%20Pages-58c4dd?style=for-the-badge&logo=githubpages&logoColor=050810" alt="Launch Live Forensics Studio" />
  </a>
  <img src="https://img.shields.io/badge/Audio%20Forensics-8--Pillar%20Audit-fc6255?style=for-the-badge" alt="8-Pillar Forensics" />
  <img src="https://img.shields.io/badge/Audio%20RAG%20%2B%20Diarization-Offline%20Zero--Dep-f0c419?style=for-the-badge" alt="Audio RAG + Diarization" />
  <a href="https://github.com/eAbhiSoft/DjPython/actions/workflows/ci.yml">
    <img src="https://github.com/eAbhiSoft/DjPython/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/MCP%20Server-13%20Agent%20Tools%20%2B%20Gemini-b388eb?style=for-the-badge" alt="13 MCP Tools + Gemini" />
</p>

> **Live Browser Audio Forensics & Spectrogram Studio:** **[https://eabhisoft.github.io/DjPython/](https://eabhisoft.github.io/DjPython/)**
>
> **DjPython v2.1** is an **AI-first, zero-dependency-capable Python library, CLI, and native MCP Server** built to be the go-to toolkit for **multi-format audio processing (`WAV`, `MP3`, `FLAC`, `M4A/AAC`, `OGG`, `OPUS`, `AIFF`, `CAF`, `MP4`), acoustic insights, semantic audio embeddings & search, constellation fingerprinting, and 5-pillar audio forensics** — with optional NumPy/SciPy acceleration and native **Google Gemini multimodal audio understanding**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Any Audio (WAV · MP3 · FLAC · M4A · OGG · AIFF · CAF)"] --> B["djpython.dsp<br/>Universal Loader · FFT/STFT · Mel · MFCC<br/>Chroma · VAD · EQ · LUFS · BPM"]
    B --> C["djpython.insights<br/>Key · Pitch F0 · Quality Score<br/>Speech/Music Executive Insights"]
    B --> D["djpython.embeddings<br/>128-Dim L2 Embeddings<br/>Cosine k-NN Index & Fingerprints"]
    B --> E["djpython.forensics<br/>Splice · Codec Cutoff · Zero-Runs<br/>50/60 Hz ENF Hum · Clipping"]
    C & E --> F["djpython.ai_providers<br/>Gemini Audio LLM + Offline Fallback"]
    C & D & E & F --> G["CLI (--agent JSON) · Stdio MCP Server · WebAudio Studio"]
```

---

## Core Capabilities

### 1. 🔎 8-Pillar Audio Forensics & Authenticity (`djpython.forensics`)
Explainable signal-processing & container-provenance probes that output a transparent **0–100 Authenticity Score**, **Risk Level (`LOW`/`MODERATE`/`HIGH`)**, and **timestamped evidence**:
- **1. Splice & Cut-and-Paste Detection:** Sliding-window quiet-percentile noise-floor tracker catching sudden background discontinuities (`> 8 dB` & `z ≥ 2.8σ`) with exact timestamps.
- **2. Format-Aware Lossy / Fake-Lossless Cutoff Detector:** Distinguishes native lossy `.mp3`/`.m4a` ceilings from fraudulent MP3/vocoder audio disguised inside `.wav`/`.flac` containers.
- **3. Synthetic / Deepfake Artifact Probes:** Flags exact digital zero-padding stretches (real mics retain thermal noise) and hyper-uniform robotic zero-jitter pitch tones.
- **4. Hann-Windowed 50/60 Hz ENF Mains-Hum Continuity:** Narrowband Goertzel DFT checking power-grid hum continuity across sequential windows to spot hidden edits.
- **5. Signal Integrity Audit:** Hard digital clipping (`±1.0` full scale) counter and DC offset bias detector.
- **6. Stereo Phase Coherence & Mono-Splice Detection:** Tracks sliding L/R correlation and Mid/Side ratio to catch mono AI voice-clone insertions or phase inversions inside stereo recordings.
- **7. Copy-Move Cloned Segment Forgery Detector:** Flags duplicated/cut-and-pasted non-periodic segments within the same recording with `(source_s → clone_s)` correlation proof.
- **8. Container & Software Metadata Provenance:** Pure-Python binary scanner for RIFF `LIST/INFO`, ID3v2 `TSSE`, MP4 `©too`, and FLAC Vorbis tags (surfacing editing/synthesis tools like Audacity, FFmpeg, or ElevenLabs).

### 2. 🗣️ Offline Speaker Diarization, Audio RAG, Watermarking & Batch Triage
- **Offline Speaker Diarization (`djpython.diarization`):** Zero-dependency VAD turn segmentation + timbre/pitch cosine clustering + **per-speaker forensic screening** (detects when one speaker is synthetic/robotic while another is organic).
- **Audio RAG Timestamped Chunk Search (`AudioVectorIndex.add_chunked`):** Index long podcasts/meetings into overlapping timestamped windows (`--chunk-sec 5`) and retrieve exact matching moments (`00:14.0 - 00:19.0`).
- **Tamper-Evident DSSS Audio Watermarking (`djpython.watermark`):** Embed an imperceptible (`~ -44 dB`, SNR > 30 dB) high-band spread-spectrum cryptographic watermark (`sign_audio`) carrying a keyed perceptual digest so `verify_audio` proves authenticity and catches post-signing cuts or edits even if metadata is stripped.
- **Batch Folder Triage Dashboard (`djpython.batch`):** Audit entire mixed-format directories (`djpython audit-dir`), rank files `HIGH → LOW` risk, cluster cross-file near-duplicates, and export standalone dark-mode **HTML / Markdown / JSON** dashboards.

### 3. 🧠 Audio Understanding & Acoustic Insights (`djpython.insights` & `djpython.ai_providers`)
- **Offline Acoustic Intelligence (`analyze_audio`):** Integrated approximate LUFS loudness, RMS/Peak/Crest factor, dynamic range classification, spectral centroid/rolloff/bandwidth/flatness, pitch $F_0$ & jitter, Krumhansl–Schmuckler musical key estimation, onset BPM tempo, energy VAD active speech/music segmentation, 0–100 acoustic quality grade, and plain-English insights.
- **Multimodal AI Understanding (`understand_audio`):** Automatically enriches acoustic & forensic outputs with **Google Gemini Audio (`gemini-2.5-flash`)** transcripts, speaker emotion, acoustic events, and action items whenever `GEMINI_API_KEY` is set—falling back cleanly to offline intelligence with zero crash!

### 3. 🧬 Audio Embeddings, Vector Search & Fingerprinting (`djpython.embeddings`)
- **128-Dim L2-Normalized Acoustic Embeddings (`embed_audio`):** Pools 52 Mel mean/std + 26 MFCC + 26 Delta-MFCC + 12 Chroma + 12 prosodic/spectral descriptors into a deterministic unit vector.
- **Persistent Vector Search (`AudioVectorIndex`):** Index entire directories of WAV files into JSON and query top-$K$ acoustically similar matches via cosine similarity.
- **Shazam-Style Constellation Fingerprinting (`fingerprint_audio`):** Extracts `(f1_bin, f2_bin, dt)` spectral peak landmarks for exact duplicate & excerpt matching.

### 4. 🎛 Universal Multi-Format I/O, Cleanup & Mixing (`djpython.dsp` & `djpython.mixer`)
- **Universal Zero-Pip-Install Decoder Cascade (`load_audio` / `save_audio`):**
  - **Pure Python stdlib:** 8/16/24/32-bit PCM WAV, **IEEE 32/64-bit float WAV**, and AIFF/AU.
  - **Auto-detected OS decoders:** **`ffmpeg`** (Linux/macOS/Windows: MP3, FLAC, M4A, AAC, OGG, OPUS, WebM, WMA, MP4/MOV) and macOS built-in **`afconvert`** (preinstalled on macOS: MP3, M4A/AAC, FLAC, AIFF, CAF, ALAC, MP4) + optional `soundfile`/`sox`.
  - **Format-Aware Forensics:** Tracks `source_format` so native MP3/M4A bandwidth ceilings are recognized as expected compression, while MP3 cutoffs hidden inside `.wav`/`.flac` containers trigger a **Fake Lossless Transcode** alert.
- Zero-dependency cleanup & conversion (`djpython process`, `djpython convert`, `djpython formats`): high-pass rumble removal, low-pass filter, silence trimming (`--trim-db`), and approximate LUFS loudness normalization (`--lufs`).
- Full backward-compatible NumPy/SciPy multi-track mixing (`mix`, `mix_tracks`, `gain`/`loud`, `fade`, `resample_audio`, `get_info`).

### 5. 🤖 Native Stdio MCP Server (`djpython mcp`)
Plug DjPython straight into **Antigravity, Claude Desktop, or Cursor** (`AGENTS.md` + `llms.txt` included):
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
Exposes 13 agent tools: `analyze_audio`, `forensics_audit`, `embed_audio`, `compare_audio`, `search_audio_index`, `understand_audio`, `process_audio`, `convert_audio`, `supported_formats`, `diarize_audio`, `sign_audio`, `verify_audio`, `audit_directory`.

---

## Quick Start (Zero Mandatory Dependencies!)

```bash
# Pure Python 3.9+ works immediately for all v2.0 AI, Embedding, Forensics & MCP tools:
pip install -e .

# Optional NumPy/SciPy acceleration + multi-track polyphase mixer:
pip install -e ".[fast]"
```

### CLI Examples

```bash
# 1. Extract acoustic insights, loudness, pitch, key, BPM & quality score
djpython analyze recording.wav
djpython analyze recording.wav --agent

# 2. Run 5-pillar audio forensics audit (Markdown or agent JSON)
djpython forensics suspect_clip.wav --markdown
djpython forensics suspect_clip.wav --agent

# 3. Generate 128-dim audio embedding & build a searchable vector index
djpython embed track.wav
djpython index ./audio_library -o library.index.json
djpython search library.index.json query.wav -k 5

# 4. Compare two audio files (embedding cosine + Shazam-style fingerprint)
djpython compare original.wav edited.wav

# 5. AI-first multimodal audio understanding (uses GEMINI_API_KEY if set, else offline)
djpython understand meeting.wav --provider auto

# 6. Zero-dependency audio cleanup & format conversion (WAV, M4A, FLAC, AIFF, CAF, MP3, OGG)
djpython process raw.mp3 -o clean.flac --highpass 80 --trim-db -40 --lufs -16
djpython convert voice_memo.m4a -o voice_memo.wav
djpython formats --agent

# 7. Offline speaker diarization, Audio RAG chunking, tamper-evident watermarking & batch triage
djpython diarize interview.m4a --markdown
djpython index ./podcasts -o rag.index.json --chunk-sec 5.0 --hop-sec 2.5
djpython sign original.wav -o signed.wav --secret my-key --issuer studio
djpython verify signed.wav --secret my-key --issuer studio
djpython audit-dir ./evidence_folder --html triage_dashboard.html --markdown triage.md

# 8. Launch native stdio MCP server (13 tools) for AI agents
djpython mcp
```

### Python API Example

```python
import djpython

insights = djpython.analyze_audio("interview.wav")
print(insights.content_type, insights.loudness_lufs_approx, insights.key_insights)

forensics = djpython.audit_audio("interview.wav")
print(forensics.authenticity_score, forensics.risk_level, forensics.splice_timestamps_s)

emb = djpython.embed_audio("interview.wav")  # 128-dim L2-normalized vector
index = djpython.AudioVectorIndex()
index.add("interview.wav")
print(index.search("query.wav", top_k=3))
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License & Copyright

[![License: eAbhiSoft EASL-1.0](https://img.shields.io/badge/License-eAbhiSoft_EASL--1.0-6366f1?style=flat-square)](https://eabhisoft.github.io/eAbhiSoft/license.html)

**Copyright © 2018–2026 [eAbhiSoft](https://eabhisoft.github.io/eAbhiSoft/) — Founded by [Abhinav Jha (`aBITnav`)](https://github.com/aBITnav)**

This project is an official artifact under the **eAbhiSoft** umbrella, licensed under the **[eAbhiSoft Public License v1.0 (`EASL-1.0`)](LICENSE)** (`LicenseRef-EASL-1.0`) — see [COPYRIGHT.md](COPYRIGHT.md), [NOTICE](NOTICE), and the [Interactive License Portal](https://eabhisoft.github.io/eAbhiSoft/license.html).
