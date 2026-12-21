# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Audio Embeddings, Cosine Vector Search & Spectral Landmark Fingerprinting.

Provides deterministic 128-dimensional L2-normalized acoustic embeddings out of
the box (zero external dependencies), persistent vector indexing for semantic /
acoustic similarity search, Shazam-style constellation fingerprinting for exact
clip matching, and clean hooks for external neural embedding backends.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from djpython.dsp import (
    SUPPORTED_AUDIO_EXTENSIONS,
    AudioBuffer,
    PathLike,
    compute_chroma,
    compute_mel_and_mfcc,
    estimate_pitch_f0,
    load_audio,
    stft_magnitudes,
)


@dataclass
class AudioEmbedding:
    """Fixed-dimensional L2-normalized vector representation of an audio clip."""

    path: str
    backend: str
    dimension: int
    vector: List[float]
    sample_rate: int
    duration_seconds: float
    sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _mean_std(matrix: Sequence[Sequence[float]], col: int) -> Tuple[float, float]:
    n = len(matrix)
    if n == 0:
        return 0.0, 0.0
    m = sum(row[col] for row in matrix) / n
    var = sum((row[col] - m) ** 2 for row in matrix) / n
    return m, math.sqrt(var)


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm < 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two equal-length vectors."""
    if len(a) != len(b) or not a:
        raise ValueError("Vectors must be non-empty and have matching dimensions.")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def embed_buffer(buf: AudioBuffer, backend: str = "spectral") -> AudioEmbedding:
    """Compute a 128-dim L2-normalized acoustic embedding from an AudioBuffer.

    Feature layout (exact 128 dimensions):
      - 26 log-Mel band means + 26 log-Mel band stds   (52 dims)
      - 13 MFCC means + 13 MFCC stds                   (26 dims)
      - 13 Delta-MFCC means + 13 Delta-MFCC stds       (26 dims)
      - 12 Pitch-class Chroma weights                  (12 dims)
      - 12 Global acoustic/prosodic/flux descriptors   (12 dims)
      Total = 128 dimensions.
    """
    if backend != "spectral":
        raise ValueError(
            f"Unsupported local backend '{backend}'. Use 'spectral' for offline embeddings."
        )
    x = buf.samples
    sr = buf.sample_rate
    if not x or sr <= 0:
        raise ValueError("Cannot embed an empty audio buffer.")

    n_fft = 512
    frames, _ = stft_magnitudes(x, n_fft=n_fft, hop_length=256, max_frames=300)
    mel_frames, mfcc_frames = compute_mel_and_mfcc(frames, sr, n_fft=n_fft, n_mels=26, n_mfcc=13)

    # First-order temporal delta MFCCs
    delta_mfcc: List[List[float]] = []
    for i in range(len(mfcc_frames)):
        prev_f = mfcc_frames[max(0, i - 1)]
        next_f = mfcc_frames[min(len(mfcc_frames) - 1, i + 1)]
        delta_mfcc.append([(next_f[k] - prev_f[k]) * 0.5 for k in range(13)])

    vec: List[float] = []
    # 52 Mel stats (scaled for balanced variance)
    for k in range(26):
        m, s = _mean_std(mel_frames, k)
        vec.append(m * 0.15)
        vec.append(s * 0.25)
    # 26 MFCC stats
    for k in range(13):
        m, s = _mean_std(mfcc_frames, k)
        vec.append(m * 0.12)
        vec.append(s * 0.20)
    # 26 Delta-MFCC stats
    for k in range(13):
        m, s = _mean_std(delta_mfcc, k)
        vec.append(m * 0.30)
        vec.append(s * 0.35)
    # 12 Chroma pitch-class weights
    chroma = compute_chroma(frames, sr, n_fft=n_fft)
    vec.extend([c * 3.0 for c in chroma])

    # 12 Global spectral / prosodic descriptors
    bin_hz = sr / float(n_fft)
    peak = max(abs(v) for v in x)
    rms = math.sqrt(sum(v * v for v in x) / len(x))
    zcr = sum(1 for i in range(1, len(x)) if (x[i] >= 0) != (x[i - 1] >= 0)) / float(max(1, len(x) - 1))
    f0, jitter = estimate_pitch_f0(x, sr)

    cents = []
    flats = []
    fluxes = []
    for idx, mag in enumerate(frames):
        ms = sum(mag) + 1e-12
        cents.append(sum((k * bin_hz) * mag[k] for k in range(len(mag))) / ms)
        nz = [v + 1e-9 for v in mag[1:]]
        geo = math.exp(sum(math.log(v) for v in nz) / len(nz))
        flats.append(min(1.0, geo / ((sum(nz) / len(nz)) + 1e-12)))
        if idx > 0:
            prev = frames[idx - 1]
            fluxes.append(sum(max(0.0, mag[k] - prev[k]) for k in range(len(mag))) / ms)

    mean_cent = sum(cents) / len(cents)
    std_cent = math.sqrt(sum((c - mean_cent) ** 2 for c in cents) / len(cents))
    mean_flat = sum(flats) / len(flats)
    mean_flux = sum(fluxes) / max(1, len(fluxes))
    std_flux = math.sqrt(sum((fl - mean_flux) ** 2 for fl in fluxes) / max(1, len(fluxes)))

    # Spectral contrast (low vs high energy ratio)
    low_e = sum(sum(mag[1:16]) for mag in frames) + 1e-9
    mid_e = sum(sum(mag[16:64]) for mag in frames) + 1e-9
    high_e = sum(sum(mag[64:]) for mag in frames) + 1e-9

    vec.extend(
        [
            mean_cent / 4000.0,
            std_cent / 2000.0,
            mean_flat * 2.0,
            zcr * 4.0,
            rms * 2.0,
            peak,
            f0 / 500.0,
            jitter * 5.0,
            mean_flux * 2.0,
            std_flux * 3.0,
            math.log10((mid_e / low_e) + 1e-6) * 0.5,
            math.log10((high_e / mid_e) + 1e-6) * 0.5,
        ]
    )

    assert len(vec) == 128, f"Expected 128 dims, got {len(vec)}"
    unit = [round(v, 6) for v in _l2_normalize(vec)]

    digest = hashlib.sha256(",".join(f"{v:.4f}" for v in unit).encode("utf-8")).hexdigest()[:16]
    return AudioEmbedding(
        path=buf.path,
        backend=backend,
        dimension=len(unit),
        vector=unit,
        sample_rate=sr,
        duration_seconds=round(buf.duration, 4),
        sha256=digest,
    )


def embed_audio(path: PathLike, backend: str = "spectral") -> AudioEmbedding:
    """Load any supported audio file and compute its 128-dim L2-normalized embedding."""
    return embed_buffer(load_audio(path), backend=backend)


def compare_audio(path_a: PathLike, path_b: PathLike, backend: str = "spectral") -> Dict[str, Any]:
    """Compare two audio files using both embedding cosine similarity and landmark overlap."""
    emb_a = embed_audio(path_a, backend=backend)
    emb_b = embed_audio(path_b, backend=backend)
    cos = cosine_similarity(emb_a.vector, emb_b.vector)
    fp_a = fingerprint_audio(path_a)
    fp_b = fingerprint_audio(path_b)
    fp_sim = fingerprint_similarity(fp_a, fp_b)
    return {
        "file_a": str(path_a),
        "file_b": str(path_b),
        "embedding_cosine_similarity": round(cos, 5),
        "fingerprint_jaccard_similarity": round(fp_sim, 5),
        "relationship": (
            "Near-Identical / Duplicate"
            if (cos > 0.96 and fp_sim > 0.45)
            else "Acoustically Very Similar"
            if cos > 0.88
            else "Moderately Related"
            if cos > 0.65
            else "Distinct Audio"
        ),
    }


@dataclass
class IndexEntry:
    """Single indexed audio track or Audio-RAG timestamped chunk inside an AudioVectorIndex."""

    id: str
    path: str
    vector: List[float]
    duration_seconds: float
    sample_rate: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    start_s: float = 0.0
    end_s: float = 0.0


def _fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


class AudioVectorIndex:
    """Lightweight JSON-persistent vector store for semantic/acoustic audio search & Audio RAG."""

    def __init__(self, entries: Optional[List[IndexEntry]] = None) -> None:
        self.entries: List[IndexEntry] = entries or []

    def add(
        self,
        path: PathLike,
        item_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        backend: str = "spectral",
    ) -> IndexEntry:
        emb = embed_audio(path, backend=backend)
        eid = item_id or Path(path).name
        entry = IndexEntry(
            id=eid,
            path=str(path),
            vector=emb.vector,
            duration_seconds=emb.duration_seconds,
            sample_rate=emb.sample_rate,
            metadata=metadata or {},
            start_s=0.0,
            end_s=emb.duration_seconds,
        )
        # Upsert by id
        self.entries = [e for e in self.entries if e.id != eid]
        self.entries.append(entry)
        return entry

    def add_chunked(
        self,
        path: PathLike,
        chunk_sec: float = 5.0,
        hop_sec: Optional[float] = None,
        item_prefix: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        backend: str = "spectral",
    ) -> int:
        """Index overlapping timestamped chunks of a long audio file for Audio RAG retrieval."""
        buf = load_audio(path)
        sr = buf.sample_rate
        n = len(buf.samples)
        if n == 0 or sr <= 0:
            return 0
        win = max(512, int(sr * max(0.5, chunk_sec)))
        hop = max(256, int(sr * max(0.25, hop_sec if hop_sec is not None else chunk_sec * 0.5)))
        prefix = item_prefix or Path(path).name

        if n <= win:
            self.add(path, item_id=f"{prefix}@0.0-{buf.duration:.1f}s", metadata=metadata, backend=backend)
            return 1

        added = 0
        pos = 0
        while pos < n:
            end = min(n, pos + win)
            if (end - pos) < int(sr * 0.4) and added > 0:
                break
            st_s = round(pos / float(sr), 2)
            en_s = round(end / float(sr), 2)
            sub_buf = AudioBuffer(
                sample_rate=sr,
                samples=buf.samples[pos:end],
                channels=1,
                path=str(path),
                source_format=buf.source_format,
                decoder_used=buf.decoder_used,
            )
            emb = embed_buffer(sub_buf, backend=backend)
            eid = f"{prefix}@{st_s:.1f}-{en_s:.1f}s"
            entry = IndexEntry(
                id=eid,
                path=str(path),
                vector=emb.vector,
                duration_seconds=emb.duration_seconds,
                sample_rate=sr,
                metadata={**(metadata or {}), "chunked": True},
                start_s=st_s,
                end_s=en_s,
            )
            self.entries = [e for e in self.entries if e.id != eid]
            self.entries.append(entry)
            added += 1
            if end >= n:
                break
            pos += hop
        return added

    def add_directory(
        self,
        directory: PathLike,
        recursive: bool = True,
        extensions: Optional[Sequence[str]] = None,
        chunk_sec: Optional[float] = None,
        hop_sec: Optional[float] = None,
    ) -> int:
        root = Path(directory)
        allowed = {e.lower() for e in (extensions or SUPPORTED_AUDIO_EXTENSIONS)}
        iterator = root.rglob("*") if recursive else root.glob("*")
        count = 0
        for audio_path in sorted(iterator):
            if audio_path.is_file() and audio_path.suffix.lower() in allowed:
                rel = str(audio_path.relative_to(root))
                if chunk_sec is not None and chunk_sec > 0:
                    count += self.add_chunked(
                        audio_path,
                        chunk_sec=chunk_sec,
                        hop_sec=hop_sec,
                        item_prefix=rel,
                    )
                else:
                    self.add(audio_path, item_id=rel)
                    count += 1
        return count

    def search_vector(self, query_vec: Sequence[float], top_k: int = 5) -> List[Dict[str, Any]]:
        scored = []
        for e in self.entries:
            sim = cosine_similarity(query_vec, e.vector)
            en_s = e.end_s if e.end_s > 0 else e.duration_seconds
            scored.append(
                {
                    "id": e.id,
                    "path": e.path,
                    "similarity": round(sim, 5),
                    "start_s": e.start_s,
                    "end_s": round(en_s, 2),
                    "timestamp_label": f"{_fmt_mmss(e.start_s)} - {_fmt_mmss(en_s)}",
                    "duration_seconds": e.duration_seconds,
                    "sample_rate": e.sample_rate,
                    "metadata": e.metadata,
                }
            )
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[: max(1, top_k)]

    def search(self, query_path: PathLike, top_k: int = 5, backend: str = "spectral") -> List[Dict[str, Any]]:
        emb = embed_audio(query_path, backend=backend)
        return self.search_vector(emb.vector, top_k=top_k)

    def save(self, path: PathLike) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": "2.2", "dimension": 128, "entries": [asdict(e) for e in self.entries]}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path: PathLike) -> "AudioVectorIndex":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = [IndexEntry(**raw) for raw in data.get("entries", [])]
        return cls(entries=entries)


# ==========================================================================
# Shazam-Style Spectral Constellation Landmark Fingerprinting
# ==========================================================================


def fingerprint_buffer(buf: AudioBuffer, peaks_per_frame: int = 3, fanout: int = 4) -> List[str]:
    """Extract constellation landmark hashes (f1_bin, f2_bin, delta_t) for clip matching."""
    frames, _ = stft_magnitudes(buf.samples, n_fft=512, hop_length=256, max_frames=260)
    # Pick top-K spectral peak bins per frame (quantized to 4-bin bands for robustness)
    landmarks: List[Tuple[int, int]] = []
    for t_idx, mag in enumerate(frames):
        # Skip DC bin 0
        indexed = [(mag[k], k // 2) for k in range(2, len(mag) - 1) if mag[k] > mag[k - 1] and mag[k] >= mag[k + 1]]
        indexed.sort(reverse=True)
        for _, f_band in indexed[:peaks_per_frame]:
            landmarks.append((t_idx, f_band))

    hashes: Set[str] = set()
    for i, (t1, f1) in enumerate(landmarks):
        paired = 0
        for j in range(i + 1, min(len(landmarks), i + 25)):
            t2, f2 = landmarks[j]
            dt = t2 - t1
            if 1 <= dt <= 12:
                token = f"{f1}:{f2}:{dt}"
                hashes.add(hashlib.blake2b(token.encode("ascii"), digest_size=6).hexdigest())
                paired += 1
                if paired >= fanout:
                    break
    return sorted(hashes)


def fingerprint_audio(path: PathLike) -> List[str]:
    """Generate spectral constellation hashes for any supported audio file."""
    return fingerprint_buffer(load_audio(path))


def fingerprint_similarity(fp_a: Sequence[str], fp_b: Sequence[str]) -> float:
    """Compute Jaccard / containment overlap between two spectral fingerprints."""
    sa, sb = set(fp_a), set(fp_b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    # Use min-size containment so short clips matching inside longer tracks still score high!
    return inter / float(min(len(sa), len(sb)))
