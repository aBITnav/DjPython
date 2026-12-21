# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""AI-First Audio Insights & Acoustic Understanding Engine for DjPython.

Extracts structured musical, acoustic, perceptual, and speech/music intelligence
from any WAV file—plus human-readable executive insights ready for dashboards
and LLM agents.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from djpython.dsp import (
    AudioBuffer,
    PathLike,
    compute_chroma,
    compute_mel_and_mfcc,
    estimate_bpm,
    estimate_pitch_f0,
    load_audio,
    stft_magnitudes,
    voice_activity_segments,
)

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Schmuckler major & minor key profiles
_MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


@dataclass
class AudioInsights:
    """Comprehensive structured insights extracted from an audio recording."""

    path: str
    sample_rate: int
    channels: int
    duration_seconds: float
    loudness_lufs_approx: float
    rms_db: float
    peak_db: float
    crest_factor_db: float
    dynamic_range_label: str
    zero_crossing_rate: float
    spectral_centroid_hz: float
    spectral_rolloff_85_hz: float
    spectral_bandwidth_hz: float
    spectral_flatness: float
    dominant_pitch_hz: float
    pitch_jitter: float
    estimated_key: str
    estimated_bpm: float
    content_type: str
    active_ratio: float
    segments: List[Dict[str, float]] = field(default_factory=list)
    chroma_profile: Dict[str, float] = field(default_factory=dict)
    mfcc_mean: List[float] = field(default_factory=list)
    quality_score: int = 0
    key_insights: List[str] = field(default_factory=list)
    source_format: str = "wav"
    decoder_used: str = "stdlib_wave"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _correlate(a: List[float], b: List[float]) -> float:
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) + 1e-12
    return num / den


def _estimate_key(chroma: List[float]) -> str:
    if sum(chroma) < 1e-9:
        return "Unknown"
    best_key = "C Major"
    best_score = -2.0
    for shift in range(12):
        rot = chroma[shift:] + chroma[:shift]
        s_maj = _correlate(rot, _MAJOR_PROFILE)
        if s_maj > best_score:
            best_score = s_maj
            best_key = f"{PITCH_CLASSES[shift]} Major"
        s_min = _correlate(rot, _MINOR_PROFILE)
        if s_min > best_score:
            best_score = s_min
            best_key = f"{PITCH_CLASSES[shift]} Minor"
    return best_key


def analyze_buffer(buf: AudioBuffer) -> AudioInsights:
    """Extract deep acoustic, spectral, musical, and perceptual insights from an AudioBuffer."""
    x = buf.samples
    sr = buf.sample_rate
    n = len(x)
    if n == 0 or sr <= 0:
        raise ValueError("Cannot analyze empty audio buffer.")

    peak = max(abs(v) for v in x)
    rms = math.sqrt(sum(v * v for v in x) / n)
    rms_db = 20.0 * math.log10(rms + 1e-9)
    peak_db = 20.0 * math.log10(peak + 1e-9)
    lufs = rms_db - 0.69
    crest_db = max(0.0, peak_db - rms_db)

    if crest_db < 6.0:
        dr_label = "Heavily Compressed / Brickwalled"
    elif crest_db < 12.0:
        dr_label = "Modern Broadcast / Streaming"
    else:
        dr_label = "Wide Natural Dynamic Range"

    zcr = sum(1 for i in range(1, n) if (x[i] >= 0) != (x[i - 1] >= 0)) / float(max(1, n - 1))

    n_fft = 512
    frames, eff_hop = stft_magnitudes(x, n_fft=n_fft, hop_length=256, max_frames=320)
    bin_hz = sr / float(n_fft)

    centroids: List[float] = []
    rolloffs: List[float] = []
    bandwidths: List[float] = []
    flatnesses: List[float] = []

    for mag in frames:
        m_sum = sum(mag) + 1e-12
        cent = sum((k * bin_hz) * mag[k] for k in range(len(mag))) / m_sum
        centroids.append(cent)
        bw = math.sqrt(sum(((k * bin_hz - cent) ** 2) * mag[k] for k in range(len(mag))) / m_sum)
        bandwidths.append(bw)

        # 85% spectral rolloff
        target = 0.85 * m_sum
        acc = 0.0
        ro = (len(mag) - 1) * bin_hz
        for k, v in enumerate(mag):
            acc += v
            if acc >= target:
                ro = k * bin_hz
                break
        rolloffs.append(ro)

        # Spectral flatness (geometric mean / arithmetic mean)
        nz = [v + 1e-9 for v in mag[1:]]
        geo = math.exp(sum(math.log(v) for v in nz) / len(nz))
        ari = sum(nz) / len(nz)
        flatnesses.append(min(1.0, geo / (ari + 1e-12)))

    mean_cent = sum(centroids) / len(centroids)
    mean_ro = sum(rolloffs) / len(rolloffs)
    mean_bw = sum(bandwidths) / len(bandwidths)
    mean_flat = sum(flatnesses) / len(flatnesses)

    _, mfcc_frames = compute_mel_and_mfcc(frames, sr, n_fft=n_fft, n_mels=26, n_mfcc=13)
    mfcc_mean = [
        round(sum(f[k] for f in mfcc_frames) / len(mfcc_frames), 4)
        for k in range(len(mfcc_frames[0]))
    ]
    chroma = compute_chroma(frames, sr, n_fft=n_fft)
    est_key = _estimate_key(chroma)
    f0, jitter = estimate_pitch_f0(x, sr)
    bpm = estimate_bpm(frames, eff_hop / float(sr))

    segments = voice_activity_segments(x, sr)
    active_dur = sum(s["end_s"] - s["start_s"] for s in segments)
    active_ratio = min(1.0, active_dur / max(1e-6, buf.duration))

    # Content type classification heuristic
    if active_ratio < 0.08 or rms_db < -50.0:
        content_type = "Silence / Ambient Floor"
    elif mean_flat > 0.45:
        content_type = "Broadband Noise / Unvoiced Percussion"
    elif 80.0 <= f0 <= 320.0 and active_ratio < 0.88 and zcr < 0.16:
        content_type = "Speech / Vocal Dominant"
    elif mean_flat < 0.12:
        content_type = "Tonal Music / Harmonic Signal"
    else:
        content_type = "Mixed Music & Speech"

    # Compute overall acoustic quality score (0..100)
    score = 100
    if peak >= 0.995:
        score -= 18  # Clipping penalty
    if rms_db < -34.0:
        score -= 15  # Very quiet recording
    if mean_flat > 0.50:
        score -= 15  # Noisy / hiss-heavy
    if sr < 16000:
        score -= 10  # Narrowband telephony
    score = max(0, min(100, score))

    # Generate actionable plain-English insights
    bullets: List[str] = [
        f"Classified as '{content_type}' ({buf.duration:.2f}s @ {sr} Hz, {buf.channels} ch; {active_ratio*100:.0f}% active energy).",
        f"Integrated loudness ~{lufs:.1f} LUFS (Peak {peak_db:.1f} dBFS, Crest {crest_db:.1f} dB → {dr_label}).",
    ]
    if f0 > 0:
        bullets.append(
            f"Dominant fundamental pitch F0 ≈ {f0:.1f} Hz (jitter {jitter*100:.2f}%); tonal center aligns with {est_key}."
        )
    else:
        bullets.append(f"No steady vocal/harmonic pitch detected; spectral centroid sits at {mean_cent:.0f} Hz.")
    if bpm > 0:
        bullets.append(f"Estimated rhythmic tempo ≈ {bpm:.1f} BPM with 85% spectral rolloff at {mean_ro:.0f} Hz.")
    if peak >= 0.995:
        bullets.append("Warning: Samples touch full scale (0 dBFS) — hard digital clipping likely present.")
    elif lufs < -24.0:
        bullets.append("Recommendation: Normalize toward -16 LUFS for streaming/podcast loudness consistency.")

    return AudioInsights(
        path=buf.path,
        sample_rate=sr,
        channels=buf.channels,
        duration_seconds=round(buf.duration, 4),
        loudness_lufs_approx=round(lufs, 2),
        rms_db=round(rms_db, 2),
        peak_db=round(peak_db, 2),
        crest_factor_db=round(crest_db, 2),
        dynamic_range_label=dr_label,
        zero_crossing_rate=round(zcr, 5),
        spectral_centroid_hz=round(mean_cent, 2),
        spectral_rolloff_85_hz=round(mean_ro, 2),
        spectral_bandwidth_hz=round(mean_bw, 2),
        spectral_flatness=round(mean_flat, 4),
        dominant_pitch_hz=round(f0, 2),
        pitch_jitter=round(jitter, 4),
        estimated_key=est_key,
        estimated_bpm=round(bpm, 1),
        content_type=content_type,
        active_ratio=round(active_ratio, 4),
        segments=segments[:32],
        chroma_profile={PITCH_CLASSES[i]: round(chroma[i], 4) for i in range(12)},
        mfcc_mean=mfcc_mean,
        quality_score=score,
        key_insights=bullets,
        source_format=buf.source_format,
        decoder_used=buf.decoder_used,
    )


def analyze_audio(path: PathLike) -> AudioInsights:
    """Load any supported audio file and return full structured AudioInsights."""
    return analyze_buffer(load_audio(path))
