"""Core DSP, WAV I/O, FFT/STFT, Mel/MFCC, Chroma, VAD & EQ engine for DjPython.

Designed to run with zero mandatory third-party dependencies (pure Python 3.9+
stdlib) while seamlessly accelerating FFT/vector ops when NumPy is installed.
"""

from __future__ import annotations

import array
import cmath
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - pure stdlib fallback
    _np = None

PathLike = Union[str, Path]


@dataclass
class AudioBuffer:
    """Normalized mono/multi-channel audio buffer in [-1.0, 1.0]."""

    sample_rate: int
    samples: List[float]  # Mono downmix for spectral/AI analysis
    channels: int = 1
    raw_channels: Optional[List[List[float]]] = None
    sample_width: int = 2
    path: str = ""

    @property
    def num_frames(self) -> int:
        return len(self.samples)

    @property
    def duration(self) -> float:
        return len(self.samples) / float(self.sample_rate) if self.sample_rate > 0 else 0.0


def load_wav(path: PathLike) -> AudioBuffer:
    """Read an uncompressed PCM WAV file (8/16/24/32-bit) into normalized floats."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"WAV file not found: {p}")

    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if nframes == 0:
        return AudioBuffer(sample_rate=sr, samples=[], channels=nch, sample_width=sw, path=str(p))

    if sw == 1:
        vals = [(b - 128.0) / 128.0 for b in raw]
    elif sw == 2:
        arr = array.array("h")
        arr.frombytes(raw)
        vals = [v / 32768.0 for v in arr]
    elif sw == 3:
        vals = []
        for i in range(0, len(raw), 3):
            b0, b1, b2 = raw[i], raw[i + 1], raw[i + 2]
            signed = b0 | (b1 << 8) | (b2 << 16)
            if signed & 0x800000:
                signed -= 0x1000000
            vals.append(signed / 8388608.0)
    elif sw == 4:
        arr = array.array("i")
        arr.frombytes(raw)
        vals = [v / 2147483648.0 for v in arr]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    if nch == 1:
        mono = vals
        ch_data = [vals]
    else:
        ch_data = [vals[c::nch] for c in range(nch)]
        inv = 1.0 / nch
        mono = [sum(ch_data[c][i] for c in range(nch)) * inv for i in range(nframes)]

    return AudioBuffer(
        sample_rate=sr,
        samples=mono,
        channels=nch,
        raw_channels=ch_data,
        sample_width=sw,
        path=str(p),
    )


def save_wav(
    path: PathLike,
    samples: Union[AudioBuffer, Sequence[float]],
    sample_rate: int = 16000,
) -> str:
    """Write normalized mono float samples (or an AudioBuffer) to a 16-bit PCM WAV file."""
    if isinstance(samples, AudioBuffer):
        sample_rate = samples.sample_rate
        raw_samples: Sequence[float] = samples.samples
    else:
        raw_samples = samples
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in raw_samples),
    )
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return str(p)


def hann_window(n: int) -> List[float]:
    if n <= 1:
        return [1.0] * n
    two_pi = 2.0 * math.pi
    denom = float(n - 1)
    return [0.5 * (1.0 - math.cos(two_pi * i / denom)) for i in range(n)]


def rfft_magnitude(frame: Sequence[float]) -> List[float]:
    """Compute single-sided FFT magnitude spectrum (uses NumPy if installed, else radix-2 FFT)."""
    n = len(frame)
    if n == 0:
        return []
    # Pad to power of 2
    p2 = 1
    while p2 < n:
        p2 <<= 1
    if _np is not None:
        arr = _np.zeros(p2, dtype=_np.float64)
        arr[:n] = frame
        spec = _np.abs(_np.fft.rfft(arr))
        return spec.tolist()

    # Iterative Cooley-Tukey Radix-2 FFT (pure Python stdlib)
    x = [complex(frame[i], 0.0) if i < n else 0j for i in range(p2)]
    j = 0
    for i in range(1, p2):
        bit = p2 >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]

    length = 2
    while length <= p2:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, p2, length):
            w = 1.0 + 0j
            for k in range(half):
                u = x[i + k]
                v = x[i + k + half] * w
                x[i + k] = u + v
                x[i + k + half] = u - v
                w *= wlen
        length <<= 1

    return [abs(x[k]) for k in range((p2 // 2) + 1)]


def stft_magnitudes(
    samples: Sequence[float],
    n_fft: int = 512,
    hop_length: int = 256,
    max_frames: int = 400,
) -> Tuple[List[List[float]], int]:
    """Compute STFT magnitude frames (subsampling evenly if audio is very long)."""
    n = len(samples)
    if n < n_fft:
        padded = list(samples) + [0.0] * (n_fft - n)
        win = hann_window(n_fft)
        return [rfft_magnitude([padded[i] * win[i] for i in range(n_fft)])], hop_length

    total_possible = 1 + (n - n_fft) // hop_length
    stride = max(1, total_possible // max_frames)
    eff_hop = hop_length * stride
    win = hann_window(n_fft)
    frames: List[List[float]] = []
    for start in range(0, n - n_fft + 1, eff_hop):
        seg = [samples[start + i] * win[i] for i in range(n_fft)]
        frames.append(rfft_magnitude(seg))
    return frames, eff_hop


def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, n_fft: int = 512, n_mels: int = 26) -> List[List[Tuple[int, float]]]:
    """Sparse triangular Mel filterbank weights for fast pure-Python projection."""
    f_min = 40.0
    f_max = min(sample_rate / 2.0, 8000.0)
    m_min = hz_to_mel(f_min)
    m_max = hz_to_mel(f_max)
    m_pts = [m_min + (m_max - m_min) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [mel_to_hz(m) for m in m_pts]
    bins = [int(math.floor((n_fft + 1) * h / sample_rate)) for h in hz_pts]
    n_bins = n_fft // 2 + 1

    filters: List[List[Tuple[int, float]]] = []
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        weights: List[Tuple[int, float]] = []
        for k in range(max(0, left), min(n_bins, right + 1)):
            if left <= k <= center:
                w = (k - left) / float(max(1, center - left))
            elif center < k <= right:
                w = (right - k) / float(max(1, right - center))
            else:
                w = 0.0
            if w > 0.0:
                weights.append((k, w))
        filters.append(weights)
    return filters


def compute_mel_and_mfcc(
    frames: Sequence[Sequence[float]],
    sample_rate: int,
    n_fft: int = 512,
    n_mels: int = 26,
    n_mfcc: int = 13,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Return log-mel filterbank energies and DCT-II MFCC frames."""
    fb = mel_filterbank(sample_rate, n_fft=n_fft, n_mels=n_mels)
    # Precompute DCT-II cosine matrix
    cos_tbl = [
        [math.cos(math.pi * k * (m + 0.5) / n_mels) for m in range(n_mels)]
        for k in range(n_mfcc)
    ]
    scale = math.sqrt(2.0 / n_mels)

    mel_frames: List[List[float]] = []
    mfcc_frames: List[List[float]] = []
    for mag in frames:
        log_mel: List[float] = []
        for filt in fb:
            energy = sum((mag[k] * mag[k]) * w for k, w in filt)
            log_mel.append(math.log(energy + 1e-9))
        mel_frames.append(log_mel)
        coeffs = [
            scale * sum(log_mel[m] * cos_tbl[k][m] for m in range(n_mels))
            for k in range(n_mfcc)
        ]
        mfcc_frames.append(coeffs)
    return mel_frames, mfcc_frames


def compute_chroma(frames: Sequence[Sequence[float]], sample_rate: int, n_fft: int = 512) -> List[float]:
    """Compute average 12-bin pitch-class chroma profile (C, C#, D, ..., B)."""
    chroma = [0.0] * 12
    if not frames:
        return chroma
    bin_hz = sample_rate / float(n_fft)
    for mag in frames:
        for k in range(1, len(mag)):
            freq = k * bin_hz
            if freq < 65.0 or freq > 4200.0:
                continue
            midi = 69.0 + 12.0 * math.log2(freq / 440.0)
            pc = int(round(midi)) % 12
            chroma[pc] += mag[k] * mag[k]
    total = sum(chroma) + 1e-12
    return [c / total for c in chroma]


def estimate_pitch_f0(
    samples: Sequence[float],
    sample_rate: int,
    f_min: float = 65.0,
    f_max: float = 600.0,
) -> Tuple[float, float]:
    """Estimate median fundamental frequency F0 (Hz) and pitch stability via autocorrelation."""
    win_len = min(len(samples), int(sample_rate * 0.04))
    if win_len < 64:
        return 0.0, 0.0
    lag_min = max(2, int(sample_rate / f_max))
    lag_max = min(win_len // 2, int(sample_rate / f_min))
    if lag_max <= lag_min:
        return 0.0, 0.0

    step = max(win_len, len(samples) // 24)
    f0s: List[float] = []
    for start in range(0, len(samples) - win_len + 1, step):
        seg = samples[start : start + win_len]
        energy = sum(x * x for x in seg)
        if energy / win_len < 1e-5:
            continue
        best_lag = 0
        best_corr = 0.0
        for lag in range(lag_min, lag_max):
            c = sum(seg[i] * seg[i + lag] for i in range(win_len - lag))
            if c > best_corr:
                best_corr = c
                best_lag = lag
        if best_lag > 0 and (best_corr / (energy + 1e-12)) > 0.35:
            f0s.append(sample_rate / float(best_lag))

    if not f0s:
        return 0.0, 0.0
    f0s.sort()
    median = f0s[len(f0s) // 2]
    mean = sum(f0s) / len(f0s)
    var = sum((v - mean) ** 2 for v in f0s) / len(f0s)
    jitter = math.sqrt(var) / (mean + 1e-9)
    return median, jitter


def estimate_bpm(frames: Sequence[Sequence[float]], hop_seconds: float) -> float:
    """Estimate tempo in BPM from spectral-flux onset autocorrelation."""
    if len(frames) < 12 or hop_seconds <= 0:
        return 0.0
    flux: List[float] = []
    for i in range(1, len(frames)):
        prev, cur = frames[i - 1], frames[i]
        flux.append(sum(max(0.0, cur[k] - prev[k]) for k in range(len(cur))))
    mean_f = sum(flux) / len(flux)
    centered = [v - mean_f for v in flux]
    min_lag = max(1, int(round((60.0 / 180.0) / hop_seconds)))
    max_lag = min(len(centered) // 2, int(round((60.0 / 60.0) / hop_seconds)))
    if max_lag <= min_lag:
        return 0.0

    best_lag = min_lag
    best_val = -1e18
    for lag in range(min_lag, max_lag + 1):
        val = sum(centered[i] * centered[i + lag] for i in range(len(centered) - lag))
        if val > best_val:
            best_val = val
            best_lag = lag
    return 60.0 / (best_lag * hop_seconds)


def voice_activity_segments(
    samples: Sequence[float],
    sample_rate: int,
    frame_ms: float = 30.0,
    threshold_db: float = -36.0,
) -> List[Dict[str, float]]:
    """Detect active non-silent segments (start_s, end_s, rms_db) via energy VAD."""
    fl = max(16, int(sample_rate * frame_ms / 1000.0))
    thresh = 10.0 ** (threshold_db / 20.0)
    segments: List[Dict[str, float]] = []
    in_seg = False
    seg_start = 0
    seg_energy = 0.0
    seg_count = 0

    for i in range(0, len(samples), fl):
        chunk = samples[i : i + fl]
        if not chunk:
            continue
        rms = math.sqrt(sum(x * x for x in chunk) / len(chunk))
        active = rms >= thresh
        if active and not in_seg:
            in_seg = True
            seg_start = i
            seg_energy = rms * rms
            seg_count = 1
        elif active and in_seg:
            seg_energy += rms * rms
            seg_count += 1
        elif not active and in_seg:
            in_seg = False
            avg_rms = math.sqrt(seg_energy / max(1, seg_count))
            segments.append(
                {
                    "start_s": round(seg_start / float(sample_rate), 3),
                    "end_s": round(i / float(sample_rate), 3),
                    "rms_db": round(20.0 * math.log10(avg_rms + 1e-9), 2),
                }
            )
    if in_seg:
        avg_rms = math.sqrt(seg_energy / max(1, seg_count))
        segments.append(
            {
                "start_s": round(seg_start / float(sample_rate), 3),
                "end_s": round(len(samples) / float(sample_rate), 3),
                "rms_db": round(20.0 * math.log10(avg_rms + 1e-9), 2),
            }
        )
    return segments


def trim_silence(
    samples: Sequence[float],
    sample_rate: int,
    threshold_db: float = -40.0,
    pad_ms: float = 40.0,
) -> List[float]:
    """Trim leading and trailing silence below threshold_db."""
    if not samples:
        return []
    thresh = 10.0 ** (threshold_db / 20.0)
    pad = int(sample_rate * pad_ms / 1000.0)
    first = 0
    while first < len(samples) and abs(samples[first]) < thresh:
        first += 1
    last = len(samples) - 1
    while last > first and abs(samples[last]) < thresh:
        last -= 1
    if first >= last:
        return []
    start = max(0, first - pad)
    end = min(len(samples), last + pad + 1)
    return list(samples[start:end])


def highpass_filter(samples: Sequence[float], sample_rate: int, cutoff_hz: float = 80.0) -> List[float]:
    """Simple zero-dependency 1st-order RC high-pass filter (rumble / DC removal)."""
    if not samples or cutoff_hz <= 0:
        return list(samples)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / float(sample_rate)
    alpha = rc / (rc + dt)
    out = [0.0] * len(samples)
    out[0] = samples[0]
    for i in range(1, len(samples)):
        out[i] = alpha * (out[i - 1] + samples[i] - samples[i - 1])
    return out


def lowpass_filter(samples: Sequence[float], sample_rate: int, cutoff_hz: float = 4000.0) -> List[float]:
    """Simple zero-dependency 1st-order RC low-pass filter."""
    if not samples or cutoff_hz <= 0 or cutoff_hz >= sample_rate / 2.0:
        return list(samples)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / float(sample_rate)
    alpha = dt / (rc + dt)
    out = [0.0] * len(samples)
    out[0] = samples[0]
    for i in range(1, len(samples)):
        out[i] = out[i - 1] + alpha * (samples[i] - out[i - 1])
    return out


def normalize_lufs_approx(samples: Sequence[float], target_lufs: float = -16.0) -> List[float]:
    """Normalize audio to an approximate integrated LUFS target with soft peak safety."""
    if not samples:
        return []
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    if rms < 1e-9:
        return list(samples)
    cur_db = 20.0 * math.log10(rms)
    # Approximate K-weighting offset (-0.69 dB)
    gain_lin = 10.0 ** ((target_lufs - (cur_db - 0.69)) / 20.0)
    scaled = [x * gain_lin for x in samples]
    peak = max(abs(x) for x in scaled)
    if peak > 0.99:
        s = 0.99 / peak
        scaled = [x * s for x in scaled]
    return scaled
