"""5-Pillar Audio Forensics & Authenticity Verification Engine for DjPython.

Implements explainable signal-processing forensic probes to flag tampering,
splicing, lossy re-encoding masquerading as lossless, synthetic/voice-clone
artifacts, ENF (50/60 Hz) power-grid hum discontinuities, and clipping/DC flaws.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence

from djpython.dsp import (
    LOSSY_FORMATS,
    AudioBuffer,
    PathLike,
    estimate_pitch_f0,
    load_audio,
    stft_magnitudes,
)


@dataclass
class ForensicFinding:
    """Single timestamped or global forensic anomaly indicator."""

    category: str  # splice | codec | synthetic | enf | integrity
    severity: str  # info | low | medium | high
    title: str
    detail: str
    timestamp_s: float = -1.0
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ForensicReport:
    """Complete explainable audio forensics & authenticity audit report."""

    path: str
    sample_rate: int
    duration_seconds: float
    authenticity_score: int  # 0 (heavily tampered/synthetic) .. 100 (clean organic)
    risk_level: str  # LOW | MODERATE | HIGH
    verdict: str
    splice_timestamps_s: List[float]
    estimated_bandwidth_hz: float
    suspected_lossy_transcode: bool
    enf_mains_hum: Dict[str, Any]
    integrity_metrics: Dict[str, Any]
    findings: List[ForensicFinding] = field(default_factory=list)
    source_format: str = "wav"
    decoder_used: str = "stdlib_wave"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["findings"] = [f.to_dict() for f in self.findings]
        return d

    def to_markdown(self) -> str:
        lines = [
            f"# DjPython Audio Forensics Report — `{self.path}`",
            "",
            f"- **Authenticity Score:** `{self.authenticity_score} / 100` (**Risk: {self.risk_level}**)",
            f"- **Verdict:** {self.verdict}",
            f"- **Format:** `{self.source_format.upper()}` (`{self.sample_rate} Hz` · `{self.duration_seconds:.2f}s` · Effective Bandwidth `~{self.estimated_bandwidth_hz:.0f} Hz` · Decoder `{self.decoder_used}`)",
            f"- **Suspected Lossy Re-Encoding:** `{'YES' if self.suspected_lossy_transcode else 'NO'}`",
            f"- **Detected Splice Candidates:** `{self.splice_timestamps_s or 'None'}`",
            f"- **ENF Mains-Hum Probe:** `{self.enf_mains_hum.get('dominant_grid', 'None')}` (SNR `{self.enf_mains_hum.get('snr_db', 0.0)} dB`)",
            "",
            "## Findings",
        ]
        if not self.findings:
            lines.append("- No significant tampering or synthetic artifacts detected.")
        else:
            for f in self.findings:
                ts = f" @ `{f.timestamp_s:.2f}s`" if f.timestamp_s >= 0 else ""
                lines.append(f"- **[{f.severity.upper()} · {f.category}] {f.title}**{ts} — {f.detail}")
        return "\n".join(lines)


def _goertzel_power(samples: Sequence[float], sample_rate: int, target_hz: float) -> float:
    """Narrowband DFT power at an exact frequency (used for 50 Hz / 60 Hz ENF hum)."""
    n = len(samples)
    if n < 32 or target_hz >= sample_rate / 2.0:
        return 0.0
    k = (n * target_hz) / float(sample_rate)
    omega = (2.0 * math.pi * k) / float(n)
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(0.0, power) / float(n * n)


def _detect_splices(
    x: Sequence[float],
    sr: int,
    findings: List[ForensicFinding],
) -> List[float]:
    """Detect sudden acoustic noise-floor jumps indicative of cut/paste splicing."""
    win = max(256, int(sr * 0.25))  # 250ms windows
    hop = max(128, win // 2)
    if len(x) < win * 4:
        return []

    floors_db: List[float] = []
    times: List[float] = []
    for start in range(0, len(x) - win + 1, hop):
        seg = x[start : start + win]
        # Estimate quiet-sample noise floor using 20th percentile of |x| in this window
        mags = sorted(abs(v) for v in seg)
        p20 = mags[max(0, int(0.20 * len(mags)) - 1)]
        floors_db.append(20.0 * math.log10(p20 + 1e-7))
        times.append((start + win * 0.5) / float(sr))

    diffs = [abs(floors_db[i] - floors_db[i - 1]) for i in range(1, len(floors_db))]
    if not diffs:
        return []
    mean_d = sum(diffs) / len(diffs)
    std_d = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / len(diffs)) + 1e-6

    splices: List[float] = []
    for i, d in enumerate(diffs):
        z = (d - mean_d) / std_d
        # Must be both statistically anomalous (z >= 2.8) AND physically meaningful (>= 8 dB jump)
        if d >= 8.0 and z >= 2.8:
            ts = round(times[i + 1], 3)
            # Merge adjacent detections within 0.35s
            if not splices or (ts - splices[-1]) > 0.35:
                splices.append(ts)
                findings.append(
                    ForensicFinding(
                        category="splice",
                        severity="high" if d >= 14.0 else "medium",
                        title="Abrupt Noise-Floor Discontinuity (Possible Splice / Edit)",
                        detail=(
                            f"Background noise floor jumped by {d:.1f} dB (z={z:.1f}σ) "
                            f"from {floors_db[i]:.1f} dBFS to {floors_db[i+1]:.1f} dBFS."
                        ),
                        timestamp_s=ts,
                        evidence={"delta_db": round(d, 2), "z_score": round(z, 2)},
                    )
                )
    return splices


def _detect_codec_cutoff(
    frames: Sequence[Sequence[float]],
    sr: int,
    n_fft: int,
    findings: List[ForensicFinding],
    source_format: str = "wav",
) -> tuple[float, bool]:
    """Detect sharp high-frequency brick-wall cutoffs typical of lossy re-encoding."""
    nyquist = sr / 2.0
    if not frames or nyquist < 8000.0:
        return nyquist, False

    n_bins = len(frames[0])
    bin_hz = sr / float(n_fft)
    avg_spec = [sum(f[k] for f in frames) / len(frames) for k in range(n_bins)]

    # Reference mid-band energy (1 kHz – 5 kHz)
    k_lo = max(1, int(1000.0 / bin_hz))
    k_hi = min(n_bins - 1, int(5000.0 / bin_hz))
    ref_e = sum(avg_spec[k_lo:k_hi]) / max(1, k_hi - k_lo) + 1e-12
    ref_db = 20.0 * math.log10(ref_e)

    # Walk downward from Nyquist to find effective upper bandwidth (> ref_db - 40 dB)
    eff_bw = 0.0
    for k in range(n_bins - 1, 0, -1):
        db = 20.0 * math.log10(avg_spec[k] + 1e-12)
        if db > ref_db - 40.0:
            eff_bw = k * bin_hz
            break

    # Check if there is a sharp brick-wall cliff significantly below Nyquist
    ratio = eff_bw / nyquist
    cutoff_present = ratio < 0.78 and eff_bw < (nyquist - 2500.0)
    is_native_lossy = source_format.lower() in LOSSY_FORMATS

    if cutoff_present and not is_native_lossy:
        findings.append(
            ForensicFinding(
                category="codec",
                severity="medium",
                title="High-Frequency Brick-Wall Spectral Cutoff (Possible Transcode / Vocoder)",
                detail=(
                    f"Lossless container ({source_format.upper()} @ {sr} Hz, Nyquist {nyquist:.0f} Hz) "
                    f"drops >40 dB above ~{eff_bw:.0f} Hz—consistent with lossy MP3/AAC "
                    f"re-encoding masquerading as lossless or bandwidth-limited neural audio synthesis."
                ),
                evidence={
                    "effective_bw_hz": round(eff_bw, 1),
                    "nyquist_hz": round(nyquist, 1),
                    "source_format": source_format,
                },
            )
        )
        return eff_bw, True

    if cutoff_present and is_native_lossy:
        # Native lossy formats naturally low-pass high frequencies; flag only as info unless extreme
        sev = "low" if (nyquist >= 11000.0 and eff_bw < 4500.0) else "info"
        findings.append(
            ForensicFinding(
                category="codec",
                severity=sev,
                title=f"Native {source_format.upper()} Codec Bandwidth Ceiling",
                detail=(
                    f"Native lossy {source_format.upper()} file rolls off above ~{eff_bw:.0f} Hz "
                    f"(Nyquist {nyquist:.0f} Hz), which is expected for psychoacoustic compression"
                    + (" (very low bitrate / aggressive vocoder bandwidth)." if sev == "low" else ".")
                ),
                evidence={
                    "effective_bw_hz": round(eff_bw, 1),
                    "nyquist_hz": round(nyquist, 1),
                    "source_format": source_format,
                },
            )
        )
        return eff_bw, False

    return eff_bw, False


def _detect_synthetic_artifacts(
    x: Sequence[float],
    sr: int,
    findings: List[ForensicFinding],
) -> Dict[str, Any]:
    """Probe for digital exact-zero stretches and robotic micro-prosody."""
    # 1. Exact digital zero runs (real microphones almost never produce 32+ exact 0.0 samples)
    zero_runs = 0
    longest_zero_run = 0
    cur_run = 0
    first_zero_ts = -1.0
    for i, v in enumerate(x):
        if v == 0.0:
            cur_run += 1
            if cur_run > longest_zero_run:
                longest_zero_run = cur_run
            if cur_run == 48:
                zero_runs += 1
                if first_zero_ts < 0:
                    first_zero_ts = i / float(sr)
        else:
            cur_run = 0

    if zero_runs > 0:
        findings.append(
            ForensicFinding(
                category="synthetic",
                severity="medium" if zero_runs >= 2 or longest_zero_run >= int(sr * 0.05) else "low",
                title="Exact Digital Zero-Padding Detected",
                detail=(
                    f"Found {zero_runs} stretch(es) of exact 0.0 samples (longest: "
                    f"{longest_zero_run} samples / {longest_zero_run*1000.0/sr:.1f} ms). "
                    f"Authentic microphone recordings retain thermal noise rather than exact zeros."
                ),
                timestamp_s=round(first_zero_ts, 3),
                evidence={"zero_runs": zero_runs, "longest_zero_samples": longest_zero_run},
            )
        )

    # 2. Micro-prosody pitch jitter probe
    f0, jitter = estimate_pitch_f0(x, sr)
    if f0 > 70.0 and jitter < 0.002:
        findings.append(
            ForensicFinding(
                category="synthetic",
                severity="low",
                title="Hyper-Uniform Pitch Stability (Oscillator / Synthetic Tone)",
                detail=(
                    f"Detected sustained F0 ≈ {f0:.1f} Hz with near-zero pitch jitter "
                    f"({jitter*100:.3f}%). Human speech typically exhibits 0.5%–3.5% micro-jitter."
                ),
                evidence={"f0_hz": round(f0, 2), "jitter": round(jitter, 5)},
            )
        )

    return {"digital_zero_runs": zero_runs, "longest_zero_samples": longest_zero_run, "f0_hz": round(f0, 2), "pitch_jitter": round(jitter, 5)}


def _probe_enf_hum(x: Sequence[float], sr: int, findings: List[ForensicFinding]) -> Dict[str, Any]:
    """Probe 50 Hz (EU/India/Asia) & 60 Hz (US) mains hum presence and continuity."""
    if len(x) < sr:
        return {"dominant_grid": "Insufficient Duration (<1s)", "snr_db": 0.0, "continuity_ok": True}

    p50 = _goertzel_power(x, sr, 50.0)
    p60 = _goertzel_power(x, sr, 60.0)
    # Adjacent reference bands (46 Hz & 64 Hz) for local SNR
    ref50 = 0.5 * (_goertzel_power(x, sr, 46.0) + _goertzel_power(x, sr, 54.0)) + 1e-12
    ref60 = 0.5 * (_goertzel_power(x, sr, 56.0) + _goertzel_power(x, sr, 64.0)) + 1e-12
    snr50 = 10.0 * math.log10((p50 + 1e-12) / ref50)
    snr60 = 10.0 * math.log10((p60 + 1e-12) / ref60)

    if snr60 > 8.0 and snr60 >= snr50:
        grid = "60 Hz (North America / Americas)"
        target_hz, snr_db = 60.0, snr60
    elif snr50 > 8.0:
        grid = "50 Hz (India / Europe / Asia)"
        target_hz, snr_db = 50.0, snr50
    else:
        return {"dominant_grid": "Not Detected", "snr_db": round(max(snr50, snr60), 2), "continuity_ok": True}

    # Check ENF power stability across 1-second chunks (sudden drop/jump suggests splice!)
    chunk_len = sr
    chunk_p = [
        _goertzel_power(x[i : i + chunk_len], sr, target_hz)
        for i in range(0, len(x) - chunk_len + 1, chunk_len)
    ]
    continuity_ok = True
    if len(chunk_p) >= 2:
        ratio = (max(chunk_p) + 1e-12) / (min(chunk_p) + 1e-12)
        if ratio > 12.0:
            continuity_ok = False
            findings.append(
                ForensicFinding(
                    category="enf",
                    severity="high",
                    title=f"ENF {int(target_hz)} Hz Mains-Hum Discontinuity",
                    detail=(
                        f"Detected strong {grid} hum (SNR {snr_db:.1f} dB) whose power varies by "
                        f"{ratio:.1f}× across 1-second windows—strong indicator of edited segments."
                    ),
                    evidence={"grid_hz": target_hz, "snr_db": round(snr_db, 2), "power_ratio": round(ratio, 2)},
                )
            )
        else:
            findings.append(
                ForensicFinding(
                    category="enf",
                    severity="info",
                    title=f"Consistent {int(target_hz)} Hz ENF Mains Hum Detected",
                    detail=f"Continuous {grid} power-grid signature present (SNR {snr_db:.1f} dB), consistent with an unedited live mains-powered environment.",
                    evidence={"grid_hz": target_hz, "snr_db": round(snr_db, 2)},
                )
            )
    return {"dominant_grid": grid, "snr_db": round(snr_db, 2), "continuity_ok": continuity_ok}


def audit_buffer(buf: AudioBuffer) -> ForensicReport:
    """Run the complete 5-pillar audio forensics audit on an AudioBuffer."""
    x = buf.samples
    sr = buf.sample_rate
    if not x or sr <= 0:
        raise ValueError("Cannot audit an empty audio buffer.")

    findings: List[ForensicFinding] = []
    n_fft = 512
    frames, _ = stft_magnitudes(x, n_fft=n_fft, hop_length=256, max_frames=320)

    # Pillar 1: Splice / Noise-Floor Discontinuity
    splices = _detect_splices(x, sr, findings)

    # Pillar 2: Codec / Re-Encoding Brick-Wall Cutoff (format-aware)
    eff_bw, suspected_lossy = _detect_codec_cutoff(
        frames, sr, n_fft, findings, source_format=buf.source_format
    )

    # Pillar 3: Synthetic / Zero-Run / Prosody Artifacts
    synth_info = _detect_synthetic_artifacts(x, sr, findings)

    # Pillar 4: 50/60 Hz ENF Mains-Hum Continuity
    enf_info = _probe_enf_hum(x, sr, findings)

    # Pillar 5: Clipping & DC Offset Integrity
    clipped = sum(1 for v in x if abs(v) >= 0.999)
    clip_pct = (clipped / float(len(x))) * 100.0
    dc_offset = sum(x) / float(len(x))
    if clip_pct > 0.15:
        findings.append(
            ForensicFinding(
                category="integrity",
                severity="medium" if clip_pct > 1.0 else "low",
                title="Hard Digital Clipping Detected",
                detail=f"{clipped} samples ({clip_pct:.2f}%) hit full scale (±1.0), distorting peaks and harmonics.",
                evidence={"clipped_samples": clipped, "clipped_percent": round(clip_pct, 3)},
            )
        )
    if abs(dc_offset) > 0.02:
        findings.append(
            ForensicFinding(
                category="integrity",
                severity="low",
                title="Significant DC Offset Bias",
                detail=f"Mean signal offset is {dc_offset:+.4f}, indicating uncalibrated ADC capture or asymmetric editing.",
                evidence={"dc_offset": round(dc_offset, 5)},
            )
        )

    # Compute transparent composite Authenticity Score (0..100)
    score = 100
    for f in findings:
        if f.severity == "high":
            score -= 26
        elif f.severity == "medium":
            score -= 14
        elif f.severity == "low":
            score -= 6
    score = max(0, min(100, score))

    if score >= 80:
        risk = "LOW"
        verdict = "Signal appears acoustically consistent with no major tampering indicators."
    elif score >= 50:
        risk = "MODERATE"
        verdict = "Notable forensic anomalies detected (e.g., transcoding, digital zero-runs, or moderate discontinuity)."
    else:
        risk = "HIGH"
        verdict = "Multiple strong tampering, splice, or synthetic artifact indicators detected—manual spectrogram review advised."

    return ForensicReport(
        path=buf.path,
        sample_rate=sr,
        duration_seconds=round(buf.duration, 4),
        authenticity_score=score,
        risk_level=risk,
        verdict=verdict,
        splice_timestamps_s=splices,
        estimated_bandwidth_hz=round(eff_bw, 1),
        suspected_lossy_transcode=suspected_lossy,
        enf_mains_hum=enf_info,
        integrity_metrics={
            "clipped_samples": clipped,
            "clipped_percent": round(clip_pct, 4),
            "dc_offset": round(dc_offset, 5),
            **synth_info,
        },
        findings=findings,
        source_format=buf.source_format,
        decoder_used=buf.decoder_used,
    )


def audit_audio(path: PathLike) -> ForensicReport:
    """Load any supported audio file and run the complete 5-pillar forensic authenticity audit."""
    return audit_buffer(load_audio(path))
