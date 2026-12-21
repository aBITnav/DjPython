# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""8-Pillar Audio Forensics & Authenticity Verification Engine for DjPython.

Implements explainable signal-processing & container-provenance forensic probes:
  1. Noise-floor splice discontinuity detection
  2. Format-aware lossy codec brick-wall / fake-lossless transcode detection
  3. Synthetic / deepfake digital zero-run & robotic pitch-jitter probes
  4. Hann-windowed 50/60 Hz ENF (Electric Network Frequency) mains-hum continuity
  5. Hard digital clipping & DC offset integrity audit
  6. Stereo L/R phase coherence & Mid/Side mono-splice detection
  7. Copy-move segment cloning / duplicated audio forgery detection
  8. Container & software provenance metadata inspection (RIFF INFO / ID3 / MP4 / FLAC)
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    stereo_analysis: Dict[str, Any] = field(default_factory=dict)
    copy_move_clones: List[Dict[str, Any]] = field(default_factory=list)
    container_metadata: Dict[str, str] = field(default_factory=dict)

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
            f"- **Copy-Move Cloned Spans:** `{len(self.copy_move_clones)}`",
            f"- **ENF Mains-Hum Probe:** `{self.enf_mains_hum.get('dominant_grid', 'None')}` (SNR `{self.enf_mains_hum.get('snr_db', 0.0)} dB`)",
        ]
        if self.container_metadata:
            meta_str = ", ".join(f"{k}={v}" for k, v in list(self.container_metadata.items())[:6])
            lines.append(f"- **Container Metadata:** `{meta_str}`")
        lines.extend(["", "## Findings"])
        if not self.findings:
            lines.append("- No significant tampering or synthetic artifacts detected.")
        else:
            for f in self.findings:
                ts = f" @ `{f.timestamp_s:.2f}s`" if f.timestamp_s >= 0 else ""
                lines.append(f"- **[{f.severity.upper()} · {f.category}] {f.title}**{ts} — {f.detail}")
        return "\n".join(lines)


def _goertzel_power(samples: Sequence[float], sample_rate: int, target_hz: float) -> float:
    """Hann-windowed narrowband DFT power at an exact frequency (for 50/60 Hz ENF hum)."""
    n = len(samples)
    if n < 32 or target_hz >= sample_rate / 2.0:
        return 0.0
    k = (n * target_hz) / float(sample_rate)
    omega = (2.0 * math.pi * k) / float(n)
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    two_pi_over_nm1 = (2.0 * math.pi) / float(n - 1)
    for i, x in enumerate(samples):
        w = 0.5 * (1.0 - math.cos(two_pi_over_nm1 * i))
        s = (x * w) + coeff * s_prev - s_prev2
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

    if p60 > 1e-6 and snr60 > 10.0 and snr60 >= snr50:
        grid = "60 Hz (North America / Americas)"
        target_hz, snr_db = 60.0, snr60
    elif p50 > 1e-6 and snr50 > 10.0:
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


# ==========================================================================
# Pillar 6: Stereo L/R Phase Coherence & Mono-Splice Detection
# ==========================================================================


def _detect_stereo_anomalies(
    buf: AudioBuffer,
    findings: List[ForensicFinding],
) -> Dict[str, Any]:
    """Detect sudden mono-collapse or phase-inversion splices inside stereo recordings."""
    if buf.channels < 2 or not buf.raw_channels or len(buf.raw_channels) < 2:
        return {"channels": buf.channels, "is_stereo": False}

    left = buf.raw_channels[0]
    right = buf.raw_channels[1]
    n = min(len(left), len(right))
    sr = buf.sample_rate
    win = max(256, int(sr * 0.25))
    hop = max(128, win // 2)
    if n < win * 3:
        return {"channels": buf.channels, "is_stereo": True, "windows_analyzed": 0}

    corrs: List[float] = []
    side_dbs: List[float] = []
    times: List[float] = []
    active_flags: List[bool] = []

    for start in range(0, n - win + 1, hop):
        l_seg = left[start : start + win]
        r_seg = right[start : start + win]
        # Subsample step=2 for speed while preserving phase accuracy
        dot = 0.0
        ll = 0.0
        rr = 0.0
        mid_sq = 0.0
        side_sq = 0.0
        cnt = 0
        for i in range(0, win, 2):
            lv = l_seg[i]
            rv = r_seg[i]
            dot += lv * rv
            ll += lv * lv
            rr += rv * rv
            mv = 0.5 * (lv + rv)
            sv = 0.5 * (lv - rv)
            mid_sq += mv * mv
            side_sq += sv * sv
            cnt += 1
        rms_mid = math.sqrt(mid_sq / max(1, cnt))
        rms_side = math.sqrt(side_sq / max(1, cnt))
        corr = dot / (math.sqrt(ll * rr) + 1e-12)
        side_db = 20.0 * math.log10((rms_side + 1e-7) / (rms_mid + 1e-7))
        corrs.append(corr)
        side_dbs.append(side_db)
        times.append((start + 0.5 * win) / float(sr))
        active_flags.append(rms_mid > 0.01)

    active_corrs = [c for c, a in zip(corrs, active_flags) if a]
    active_sides = [s for s, a in zip(side_dbs, active_flags) if a]
    if not active_corrs:
        return {"channels": buf.channels, "is_stereo": True, "windows_analyzed": len(corrs)}

    med_corr = sorted(active_corrs)[len(active_corrs) // 2]
    med_side_db = sorted(active_sides)[len(active_sides) // 2]

    mono_splice_times: List[float] = []
    phase_inv_times: List[float] = []

    # True stereo track with isolated exact-mono insertion (e.g. mono TTS/voice-clone splice)
    if med_corr < 0.90 and med_side_db > -24.0:
        for t, c, sdb, act in zip(times, corrs, side_dbs, active_flags):
            if act and c >= 0.996 and sdb < -40.0:
                if not mono_splice_times or (t - mono_splice_times[-1]) > 0.45:
                    mono_splice_times.append(round(t, 3))
                    findings.append(
                        ForensicFinding(
                            category="stereo",
                            severity="high",
                            title="Stereo-to-Mono Channel Collapse (Suspected Mono Splice / Voice Clone)",
                            detail=(
                                f"Genuine stereo field (median L/R corr={med_corr:.2f}, Side/Mid={med_side_db:.1f} dB) "
                                f"collapses abruptly to exact mono (corr={c:.4f}, Side/Mid={sdb:.1f} dB)."
                            ),
                            timestamp_s=round(t, 3),
                            evidence={"lr_corr": round(c, 4), "side_mid_db": round(sdb, 1)},
                        )
                    )

    if med_corr > 0.2:
        for t, c, act in zip(times, corrs, active_flags):
            if act and c < -0.60:
                if not phase_inv_times or (t - phase_inv_times[-1]) > 0.45:
                    phase_inv_times.append(round(t, 3))
                    findings.append(
                        ForensicFinding(
                            category="stereo",
                            severity="medium",
                            title="Stereo Phase Inversion Anomaly",
                            detail=f"L/R correlation inverted sharply to {c:.2f} (median {med_corr:.2f}).",
                            timestamp_s=round(t, 3),
                            evidence={"lr_corr": round(c, 4)},
                        )
                    )

    return {
        "channels": buf.channels,
        "is_stereo": True,
        "median_lr_correlation": round(med_corr, 4),
        "median_side_mid_db": round(med_side_db, 2),
        "mono_splice_timestamps_s": mono_splice_times,
        "phase_inversion_timestamps_s": phase_inv_times,
    }


# ==========================================================================
# Pillar 7: Copy-Move Forgery / Cloned Segment Detection
# ==========================================================================


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    ma = sum(a) / n
    mb = sum(b) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for x, y in zip(a, b):
        dx = x - ma
        dy = y - mb
        num += dx * dy
        da += dx * dx
        db += dy * dy
    den = math.sqrt(da * db)
    return num / den if den > 1e-12 else 0.0


def _detect_copy_move(
    x: Sequence[float],
    sr: int,
    findings: List[ForensicFinding],
) -> List[Dict[str, Any]]:
    """Detect non-periodic copy-pasted/cloned segments within the same recording."""
    win = max(512, int(sr * 0.35))
    hop = max(256, int(sr * 0.05))
    min_sep_windows = max(2, int(0.50 / 0.05))
    n = len(x)
    if n < win * 3:
        return []

    # Build lightweight subsampled waveform signatures (96 points per 350ms window)
    sig_pts = 96
    step = max(1, win // sig_pts)
    sigs: List[Tuple[float, float, List[float], int]] = []  # (time_s, rms, vec, start_idx)
    max_windows = 260
    actual_hop = max(hop, (n - win) // max(1, max_windows))

    for start in range(0, n - win + 1, actual_hop):
        seg = [x[start + k * step] for k in range(sig_pts) if start + k * step < n]
        if len(seg) < sig_pts:
            continue
        rms = math.sqrt(sum(v * v for v in seg) / sig_pts)
        if rms < 0.008:
            continue
        # Reject pure periodic oscillators/sines by verifying small sample shift breaks correlation
        shifted = [x[start + k * step + 7] for k in range(sig_pts) if start + k * step + 7 < n]
        if len(shifted) == sig_pts and _pearson(seg, shifted) > 0.88:
            continue
        sigs.append((start / float(sr), rms, seg, start))

    clones: List[Dict[str, Any]] = []
    for i in range(len(sigs)):
        t1, r1, v1, s1 = sigs[i]
        for j in range(i + 1, len(sigs)):
            t2, r2, v2, s2 = sigs[j]
            if (t2 - t1) < 0.50:
                continue
            if abs(r1 - r2) / max(r1, r2, 1e-6) > 0.05:
                continue
            corr = _pearson(v1, v2)
            if corr >= 0.992:
                # Confirm on fine raw samples to rule out coincidence
                fine_n = min(400, win, n - s2)
                fine_corr = _pearson(x[s1 : s1 + fine_n], x[s2 : s2 + fine_n])
                if fine_corr >= 0.990:
                    # Deduplicate overlapping windows from same cloned region
                    dup = False
                    for c in clones:
                        if abs(c["source_s"] - t1) < 0.45 and abs(c["clone_s"] - t2) < 0.45:
                            dup = True
                            break
                    if not dup:
                        entry = {
                            "source_s": round(t1, 3),
                            "clone_s": round(t2, 3),
                            "window_s": round(win / float(sr), 3),
                            "correlation": round(fine_corr, 5),
                        }
                        clones.append(entry)
                        if len(clones) >= 6:
                            break
        if len(clones) >= 6:
            break

    for c in clones:
        findings.append(
            ForensicFinding(
                category="copy_move",
                severity="high",
                title="Copy-Move Cloned Audio Segment Detected",
                detail=(
                    f"Segment at {c['source_s']:.2f}s appears duplicated at {c['clone_s']:.2f}s "
                    f"(waveform correlation {c['correlation']:.4f} over {c['window_s']:.2f}s)—"
                    f"strong indicator of cut/paste audio cloning."
                ),
                timestamp_s=c["clone_s"],
                evidence=c,
            )
        )
    return clones


# ==========================================================================
# Pillar 8: Container & Software Provenance Metadata Inspection
# ==========================================================================

_EDIT_SOFTWARE_HINTS = (
    "audacity",
    "lavf",
    "ffmpeg",
    "adobe",
    "audition",
    "premiere",
    "sox",
    "garageband",
    "logic pro",
    "ableton",
    "pro tools",
    "reaper",
    "descript",
)
_SYNTH_SOFTWARE_HINTS = ("elevenlabs", "playht", "murf", "resemble", "bark", "coqui", "xtts", "suno", "udio")


def extract_audio_metadata(path: PathLike) -> Dict[str, str]:
    """Pure-Python binary header metadata extractor (RIFF INFO, ID3v2, MP4 atoms, FLAC Vorbis)."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {}
    size = p.stat().st_size
    with p.open("rb") as fh:
        head = fh.read(min(size, 65536))
        tail = b""
        if size > 65536:
            fh.seek(max(0, size - 65536))
            tail = fh.read(65536)

    meta: Dict[str, str] = {}
    ext = p.suffix.lower()

    # 1. WAV RIFF LIST/INFO & DJWM chunks
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        for blob in (head, tail):
            idx = blob.find(b"INFO")
            if idx != -1:
                pos = idx + 4
                end = min(len(blob), idx + 4096)
                known = {
                    b"ISFT": "software",
                    b"IART": "artist",
                    b"INAM": "title",
                    b"ICRD": "date",
                    b"ICMT": "comment",
                    b"IENG": "engineer",
                }
                while pos + 8 <= end:
                    tag = blob[pos : pos + 4]
                    if tag not in known:
                        break
                    sz = struct.unpack_from("<I", blob, pos + 4)[0]
                    val = blob[pos + 8 : pos + 8 + min(sz, 512)].split(b"\x00", 1)[0]
                    text = val.decode("utf-8", errors="ignore").strip()
                    if text:
                        meta[known[tag]] = text
                    pos += 8 + sz + (sz & 1)
            if b"DJWM" in blob:
                meta["djpython_watermark_chunk"] = "present"

    # 2. MP3 ID3v2 frames
    if head[:3] == b"ID3" and len(head) >= 10:
        id3_tags = {b"TSSE": "software", b"TENC": "encoded_by", b"TIT2": "title", b"TPE1": "artist"}
        for frame_id, key in id3_tags.items():
            pos = head.find(frame_id)
            if pos != -1 and pos + 11 < len(head):
                fsize = struct.unpack_from(">I", head, pos + 4)[0]
                if 1 <= fsize <= 512:
                    raw = head[pos + 11 : pos + 10 + fsize].replace(b"\x00", b"")
                    text = raw.decode("utf-8", errors="ignore").strip()
                    if text:
                        meta[key] = text

    # 3. MP4/M4A ilst atoms (©too, ©nam, ©ART)
    if b"ftyp" in head[:32] or ext in (".m4a", ".mp4", ".mov"):
        mp4_atoms = {b"\xa9too": "software", b"\xa9nam": "title", b"\xa9ART": "artist", b"\xa9day": "date"}
        for blob in (head, tail):
            for atom, key in mp4_atoms.items():
                pos = blob.find(atom)
                if pos != -1:
                    dpos = blob.find(b"data", pos, pos + 64)
                    if dpos != -1 and dpos + 12 < len(blob):
                        dsz = struct.unpack_from(">I", blob, dpos - 4)[0]
                        if 16 < dsz <= 512:
                            raw = blob[dpos + 12 : dpos - 4 + dsz]
                            text = raw.decode("utf-8", errors="ignore").strip()
                            if text:
                                meta[key] = text

    # 4. FLAC VORBIS_COMMENT block (type 4)
    if head[:4] == b"fLaC":
        pos = 4
        while pos + 4 <= len(head):
            hdr = head[pos]
            is_last = bool(hdr & 0x80)
            btype = hdr & 0x7F
            blen = (head[pos + 1] << 16) | (head[pos + 2] << 8) | head[pos + 3]
            bstart = pos + 4
            if btype == 4 and bstart + blen <= len(head):
                vpos = bstart
                if vpos + 4 <= bstart + blen:
                    vlen = struct.unpack_from("<I", head, vpos)[0]
                    vpos += 4
                    vendor = head[vpos : vpos + min(vlen, 256)].decode("utf-8", errors="ignore").strip()
                    if vendor:
                        meta["software"] = vendor
                    vpos += vlen
                if vpos + 4 <= bstart + blen:
                    n_comments = struct.unpack_from("<I", head, vpos)[0]
                    vpos += 4
                    for _ in range(min(n_comments, 32)):
                        if vpos + 4 > bstart + blen:
                            break
                        clen = struct.unpack_from("<I", head, vpos)[0]
                        vpos += 4
                        cstr = head[vpos : vpos + min(clen, 256)].decode("utf-8", errors="ignore")
                        vpos += clen
                        if "=" in cstr:
                            ck, cv = cstr.split("=", 1)
                            ck_l = ck.strip().lower()
                            if ck_l in ("encoder", "software"):
                                meta["software"] = cv.strip()
                            elif ck_l in ("title", "artist", "date", "comment"):
                                meta[ck_l] = cv.strip()
                break
            pos = bstart + blen
            if is_last:
                break

    return meta


def _audit_metadata(path_str: str, findings: List[ForensicFinding]) -> Dict[str, str]:
    if not path_str:
        return {}
    meta = extract_audio_metadata(path_str)
    if not meta:
        return {}
    sw = " ".join(meta.values()).lower()
    for hint in _SYNTH_SOFTWARE_HINTS:
        if re.search(rf"\b{re.escape(hint)}", sw):
            findings.append(
                ForensicFinding(
                    category="metadata",
                    severity="high",
                    title=f"AI Synthesis Tool Signature in Metadata ({hint})",
                    detail=f"Container metadata references AI audio generator '{hint}': {meta}.",
                    evidence=dict(meta),
                )
            )
            return meta
    for hint in _EDIT_SOFTWARE_HINTS:
        if hint in sw:
            findings.append(
                ForensicFinding(
                    category="metadata",
                    severity="info",
                    title="Post-Processing / Editing Software Tag Found",
                    detail=f"Container header records processing software '{meta.get('software', hint)}' (indicates re-export/editing after raw capture).",
                    evidence=dict(meta),
                )
            )
            break
    return meta


def audit_buffer(buf: AudioBuffer) -> ForensicReport:
    """Run the complete 8-pillar audio forensics audit on an AudioBuffer."""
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

    # Pillar 4: Hann-Windowed 50/60 Hz ENF Mains-Hum Continuity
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

    # Pillar 6: Stereo Phase Coherence & Mono-Splice Detection
    stereo_info = _detect_stereo_anomalies(buf, findings)

    # Pillar 7: Copy-Move Cloned Segment Forgery Detection
    clones = _detect_copy_move(x, sr, findings)

    # Pillar 8: Container & Software Metadata Provenance
    meta_info = _audit_metadata(buf.path, findings)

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
        verdict = "Multiple strong tampering, splice, cloning, or synthetic artifact indicators detected—manual spectrogram review advised."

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
        stereo_analysis=stereo_info,
        copy_move_clones=clones,
        container_metadata=meta_info,
    )


def audit_audio(path: PathLike) -> ForensicReport:
    """Load any supported audio file and run the complete 8-pillar forensic authenticity audit."""
    return audit_buffer(load_audio(path))
