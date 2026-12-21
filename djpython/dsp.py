# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Core DSP, WAV I/O, FFT/STFT, Mel/MFCC, Chroma, VAD & EQ engine for DjPython.

Designed to run with zero mandatory third-party dependencies (pure Python 3.9+
stdlib) while seamlessly accelerating FFT/vector ops when NumPy is installed.
"""

from __future__ import annotations

import array
import cmath
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - pure stdlib fallback
    _np = None

try:
    import aifc as _aifc  # type: ignore  # Removed in Python 3.13
except ImportError:  # pragma: no cover
    _aifc = None

try:
    import sunau as _sunau  # type: ignore  # Removed in Python 3.13
except ImportError:  # pragma: no cover
    _sunau = None

PathLike = Union[str, Path]

SUPPORTED_AUDIO_EXTENSIONS: Tuple[str, ...] = (
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".aiff",
    ".aif",
    ".aifc",
    ".caf",
    ".au",
    ".snd",
    ".wma",
    ".webm",
    ".mp4",
    ".mov",
    ".amr",
    ".3gp",
)

LOSSY_FORMATS = frozenset(
    {"mp3", "m4a", "aac", "ogg", "opus", "wma", "webm", "amr", "3gp", "mp4", "mov"}
)

LOSSLESS_FORMATS = frozenset({"wav", "flac", "aiff", "aif", "aifc", "caf", "au", "snd", "alac"})


@dataclass
class AudioBuffer:
    """Normalized mono/multi-channel audio buffer in [-1.0, 1.0]."""

    sample_rate: int
    samples: List[float]  # Mono downmix for spectral/AI analysis
    channels: int = 1
    raw_channels: Optional[List[List[float]]] = None
    sample_width: int = 2
    path: str = ""
    source_format: str = "wav"
    decoder_used: str = "stdlib_wave"

    @property
    def num_frames(self) -> int:
        return len(self.samples)

    @property
    def duration(self) -> float:
        return len(self.samples) / float(self.sample_rate) if self.sample_rate > 0 else 0.0


def available_decoders() -> Dict[str, Any]:
    """Report which audio decoders/encoders are available on the current machine."""
    has_ffmpeg = shutil.which("ffmpeg") is not None
    has_afconvert = shutil.which("afconvert") is not None
    has_sox = shutil.which("sox") is not None
    has_sf = False
    try:
        import soundfile  # type: ignore  # noqa: F401
        has_sf = True
    except ImportError:
        pass

    formats = [".wav"]
    if _aifc is not None or has_afconvert or has_ffmpeg or has_sf:
        formats.extend([".aiff", ".aif", ".aifc"])
    if _sunau is not None or has_ffmpeg or has_sox:
        formats.extend([".au", ".snd"])
    if has_afconvert or has_ffmpeg or has_sf or has_sox:
        formats.extend([".flac", ".caf"])
    if has_afconvert or has_ffmpeg:
        formats.extend([".mp3", ".m4a", ".aac", ".mp4", ".mov", ".amr", ".3gp"])
    if has_ffmpeg or has_sf or has_sox:
        formats.extend([".ogg", ".opus"])
    if has_ffmpeg:
        formats.extend([".wma", ".webm"])

    # Deduplicate preserving order
    seen = set()
    uniq_formats = [f for f in formats if not (f in seen or seen.add(f))]
    return {
        "native_stdlib": ["wav_pcm", "wav_ieee_float"]
        + (["aiff"] if _aifc else [])
        + (["au"] if _sunau else []),
        "system_backends": {
            "ffmpeg": has_ffmpeg,
            "afconvert_macos": has_afconvert,
            "sox": has_sox,
        },
        "python_backends": {
            "soundfile": has_sf,
            "numpy_fft": _np is not None,
        },
        "supported_extensions": uniq_formats,
    }


def _downmix_interleaved(vals: Sequence[float], nch: int, nframes: int) -> Tuple[List[float], List[List[float]]]:
    if nch == 1:
        mono = list(vals)
        return mono, [mono]
    ch_data = [list(vals[c::nch]) for c in range(nch)]
    inv = 1.0 / float(nch)
    mono = [sum(ch_data[c][i] for c in range(nch)) * inv for i in range(nframes)]
    return mono, ch_data


def _load_wav_riff_fallback(p: Path) -> Optional[AudioBuffer]:
    """Pure-Python RIFF parser for IEEE 32/64-bit float WAV (tag 3) & WAVE_FORMAT_EXTENSIBLE (0xFFFE) PCM."""
    data = p.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    fmt_tag = 0
    nch = 0
    sr = 0
    bits = 0
    raw_audio = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csize = struct.unpack_from("<I", data, pos + 4)[0]
        cstart = pos + 8
        cend = min(len(data), cstart + csize)
        if cid == b"fmt " and csize >= 16:
            fmt_tag, nch, sr, _, _, bits = struct.unpack_from("<HHIIHH", data, cstart)
            # WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID first 2 bytes
            if fmt_tag == 0xFFFE and csize >= 26:
                fmt_tag = struct.unpack_from("<H", data, cstart + 24)[0]
        elif cid == b"data":
            raw_audio = data[cstart:cend]
        pos = cend + (csize & 1)

    if nch <= 0 or sr <= 0 or not raw_audio:
        return None

    sw = bits // 8
    if fmt_tag == 3 and bits in (32, 64):
        count = len(raw_audio) // sw
        fmt_char = "f" if bits == 32 else "d"
        arr = array.array(fmt_char)
        arr.frombytes(raw_audio[: count * sw])
        vals = [max(-1.0, min(1.0, float(v))) for v in arr]
        decoder = "stdlib_riff_float"
    elif fmt_tag == 1 and sw in (1, 2, 3, 4):
        if sw == 1:
            vals = [(b - 128.0) / 128.0 for b in raw_audio]
        elif sw == 2:
            arr_i16 = array.array("h")
            arr_i16.frombytes(raw_audio[: (len(raw_audio) // 2) * 2])
            vals = [v / 32768.0 for v in arr_i16]
        elif sw == 3:
            vals = []
            for i in range(0, len(raw_audio) - 2, 3):
                b0, b1, b2 = raw_audio[i], raw_audio[i + 1], raw_audio[i + 2]
                signed = b0 | (b1 << 8) | (b2 << 16)
                if signed & 0x800000:
                    signed -= 0x1000000
                vals.append(signed / 8388608.0)
        else:
            arr_i32 = array.array("i")
            arr_i32.frombytes(raw_audio[: (len(raw_audio) // 4) * 4])
            vals = [v / 2147483648.0 for v in arr_i32]
        decoder = "stdlib_riff_extensible"
    else:
        return None

    nframes = len(vals) // nch
    mono, ch_data = _downmix_interleaved(vals, nch, nframes)
    return AudioBuffer(
        sample_rate=sr,
        samples=mono,
        channels=nch,
        raw_channels=ch_data,
        sample_width=sw,
        path=str(p),
        source_format="wav",
        decoder_used=decoder,
    )


def _load_wav_stdlib(p: Path) -> AudioBuffer:
    """Read an uncompressed PCM WAV (or IEEE float / extensible WAV) using pure stdlib."""
    try:
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except wave.Error:
        alt = _load_wav_riff_fallback(p)
        if alt is not None:
            return alt
        raise

    if nframes == 0:
        return AudioBuffer(
            sample_rate=sr,
            samples=[],
            channels=nch,
            sample_width=sw,
            path=str(p),
            source_format="wav",
            decoder_used="stdlib_wave",
        )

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

    mono, ch_data = _downmix_interleaved(vals, nch, nframes)
    return AudioBuffer(
        sample_rate=sr,
        samples=mono,
        channels=nch,
        raw_channels=ch_data,
        sample_width=sw,
        path=str(p),
        source_format="wav",
        decoder_used="stdlib_wave",
    )


def _load_aiff_stdlib(p: Path) -> Optional[AudioBuffer]:
    """Read uncompressed AIFF/AIFC using Python stdlib aifc (when available)."""
    if _aifc is None:
        return None
    try:
        with _aifc.open(str(p), "rb") as af:
            sr = af.getframerate()
            nch = af.getnchannels()
            sw = af.getsampwidth()
            nframes = af.getnframes()
            raw = af.readframes(nframes)
    except Exception:
        return None

    if nframes == 0:
        return AudioBuffer(
            sample_rate=sr,
            samples=[],
            channels=nch,
            sample_width=sw,
            path=str(p),
            source_format=p.suffix.lower().lstrip(".") or "aiff",
            decoder_used="stdlib_aifc",
        )

    # AIFF is big-endian signed PCM
    if sw == 1:
        vals = [struct.unpack_from(">b", raw, i)[0] / 128.0 for i in range(len(raw))]
    elif sw == 2:
        count = len(raw) // 2
        vals = [v / 32768.0 for v in struct.unpack(f">{count}h", raw[: count * 2])]
    elif sw == 3:
        vals = []
        for i in range(0, len(raw), 3):
            b0, b1, b2 = raw[i], raw[i + 1], raw[i + 2]
            signed = (b0 << 16) | (b1 << 8) | b2
            if signed & 0x800000:
                signed -= 0x1000000
            vals.append(signed / 8388608.0)
    elif sw == 4:
        count = len(raw) // 4
        vals = [v / 2147483648.0 for v in struct.unpack(f">{count}i", raw[: count * 4])]
    else:
        return None

    mono, ch_data = _downmix_interleaved(vals, nch, nframes)
    return AudioBuffer(
        sample_rate=sr,
        samples=mono,
        channels=nch,
        raw_channels=ch_data,
        sample_width=sw,
        path=str(p),
        source_format=p.suffix.lower().lstrip(".") or "aiff",
        decoder_used="stdlib_aifc",
    )


def _decode_via_external_to_wav(p: Path) -> Tuple[AudioBuffer, str]:
    """Decode any audio/video-audio format via ffmpeg, macOS afconvert, sox, or soundfile."""
    src_fmt = p.suffix.lower().lstrip(".") or "unknown"
    errors: List[str] = []

    # 1. Try optional soundfile (libsndfile: FLAC, OGG, OPUS, WAV, AIFF, CAF)
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(p), dtype="float64", always_2d=True)
        nframes, nch = data.shape
        ch_data = [data[:, c].tolist() for c in range(nch)]
        mono = (data.mean(axis=1)).tolist() if nch > 1 else ch_data[0]
        return (
            AudioBuffer(
                sample_rate=int(sr),
                samples=mono,
                channels=int(nch),
                raw_channels=ch_data,
                sample_width=2,
                path=str(p),
                source_format=src_fmt,
                decoder_used="soundfile",
            ),
            "soundfile",
        )
    except ImportError:
        pass
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    # 2. Try ffmpeg (cross-platform universal decoder)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "decoded.wav"
            proc = subprocess.run(
                [ffmpeg_bin, "-v", "error", "-y", "-i", str(p), "-vn", "-c:a", "pcm_s16le", str(tmp_wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                buf = _load_wav_stdlib(tmp_wav)
                buf.path = str(p)
                buf.source_format = src_fmt
                buf.decoder_used = "ffmpeg"
                return buf, "ffmpeg"
            errors.append(f"ffmpeg: {proc.stderr.strip() or proc.returncode}")

    # 3. Try macOS built-in afconvert (MP3, M4A, AAC, FLAC, AIFF, CAF, ALAC, AMR, MP4)
    afconvert_bin = shutil.which("afconvert")
    if afconvert_bin:
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "decoded.wav"
            proc = subprocess.run(
                [afconvert_bin, "-f", "WAVE", "-d", "LEI16", str(p), str(tmp_wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                buf = _load_wav_stdlib(tmp_wav)
                buf.path = str(p)
                buf.source_format = src_fmt
                buf.decoder_used = "afconvert"
                return buf, "afconvert"
            errors.append(f"afconvert: {proc.stderr.strip() or proc.returncode}")

    # 4. Try sox
    sox_bin = shutil.which("sox")
    if sox_bin:
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "decoded.wav"
            proc = subprocess.run(
                [sox_bin, str(p), "-b", "16", "-e", "signed-integer", str(tmp_wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                buf = _load_wav_stdlib(tmp_wav)
                buf.path = str(p)
                buf.source_format = src_fmt
                buf.decoder_used = "sox"
                return buf, "sox"
            errors.append(f"sox: {proc.stderr.strip() or proc.returncode}")

    detail = "; ".join(errors) if errors else "no system decoder found"
    raise RuntimeError(
        f"Cannot decode audio file '{p}' (.{src_fmt}): {detail}. "
        f"Install ffmpeg (e.g. 'brew install ffmpeg' or 'apt install ffmpeg') "
        f"or 'pip install soundfile' to enable universal format decoding."
    )


def load_audio(path: PathLike) -> AudioBuffer:
    """Load ANY supported audio format (WAV, MP3, FLAC, M4A, AAC, OGG, OPUS, AIFF, CAF, MP4).

    Uses a zero-dependency decoder cascade:
      1. Pure Python stdlib for PCM/IEEE-float WAV and AIFF.
      2. Optional soundfile (libsndfile) if installed.
      3. Auto-detected system decoders: ffmpeg, macOS afconvert, or sox.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    ext = p.suffix.lower()
    if ext == ".wav":
        try:
            return _load_wav_stdlib(p)
        except Exception:
            # Compressed WAV (e.g. ADPCM / mu-law / MP3-in-WAV) falls through to system decoder
            buf, _ = _decode_via_external_to_wav(p)
            return buf

    if ext in (".aiff", ".aif", ".aifc"):
        aiff_buf = _load_aiff_stdlib(p)
        if aiff_buf is not None:
            return aiff_buf

    buf, _ = _decode_via_external_to_wav(p)
    return buf


def load_wav(path: PathLike) -> AudioBuffer:
    """Load a WAV (or any other supported audio format) into a normalized AudioBuffer."""
    return load_audio(path)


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


def save_audio(
    path: PathLike,
    samples: Union[AudioBuffer, Sequence[float]],
    sample_rate: int = 16000,
) -> str:
    """Write audio to WAV, M4A/AAC, FLAC, MP3, OGG, OPUS, AIFF, or CAF based on extension."""
    p = Path(path)
    ext = p.suffix.lower() or ".wav"
    if ext == ".wav":
        return save_wav(p, samples, sample_rate=sample_rate)

    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "stage.wav"
        save_wav(tmp_wav, samples, sample_rate=sample_rate)

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            proc = subprocess.run(
                [ffmpeg_bin, "-v", "error", "-y", "-i", str(tmp_wav), str(p)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and p.exists():
                return str(p)

        afconvert_bin = shutil.which("afconvert")
        if afconvert_bin:
            af_map = {
                ".m4a": ("m4af", "aac"),
                ".aac": ("adts", "aac"),
                ".flac": ("flac", "flac"),
                ".aiff": ("AIFF", "BEI16"),
                ".aif": ("AIFF", "BEI16"),
                ".aifc": ("AIFC", "BEI16"),
                ".caf": ("caff", "LEI16"),
            }
            if ext in af_map:
                ffmt, dfmt = af_map[ext]
                proc = subprocess.run(
                    [afconvert_bin, "-f", ffmt, "-d", dfmt, str(tmp_wav), str(p)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0 and p.exists():
                    return str(p)

    raise RuntimeError(
        f"Cannot encode output format '{ext}' for '{p}'. "
        f"Use .wav (always built-in), or install ffmpeg (macOS afconvert supports .m4a/.aac/.flac/.aiff/.caf)."
    )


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
