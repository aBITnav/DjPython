# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Vectorized WAV audio processing and mixing primitives."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence, Union

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample, resample_poly

PathLike = Union[str, Path]
FadeCurve = Literal["linear", "cosine", "exponential"]
LengthMode = Literal["pad", "truncate"]
WavSubtype = Literal["int16", "int32", "float32"]

_INT16_SCALE = 32768.0
_INT16_MAX = 32767.0
_INT32_SCALE = 2147483648.0
_INT32_MAX = 2147483647.0
_UINT8_OFFSET = 128.0


@dataclass(frozen=True)
class AudioInfo:
    """Metadata and basic signal statistics for a WAV audio file."""

    path: str
    sample_rate: int
    channels: int
    num_frames: int
    duration_seconds: float
    dtype: str
    peak: float
    rms: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def _raw_to_float32(data: np.ndarray) -> np.ndarray:
    """Convert raw WAV PCM or float samples to normalized float32 in [-1.0, 1.0]."""
    if data.dtype == np.uint8:
        return ((data.astype(np.float32) - _UINT8_OFFSET) / _UINT8_OFFSET).astype(
            np.float32
        )
    if data.dtype == np.int16:
        return (data.astype(np.float32) / _INT16_SCALE).astype(np.float32)
    if data.dtype == np.int32:
        return (data.astype(np.float32) / _INT32_SCALE).astype(np.float32)
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32, copy=True)
    raise ValueError(f"Unsupported WAV sample dtype: {data.dtype}")


def read_wav(source: PathLike) -> tuple[int, np.ndarray]:
    """Read a WAV file and return ``(sample_rate, float32_audio)``.

    Audio samples are normalized into ``[-1.0, 1.0]`` as ``np.float32``.
    Mono files return shape ``(N,)``; multi-channel files return ``(N, C)``.
    """
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    sample_rate, raw = wavfile.read(path)
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate in {path}: {sample_rate}")

    audio = _raw_to_float32(np.asarray(raw))
    return int(sample_rate), audio


def write_wav(
    dest: PathLike,
    sample_rate: int,
    audio: np.ndarray,
    *,
    normalize: bool = False,
    target_peak: float = 0.99,
    subtype: WavSubtype = "int16",
) -> Path:
    """Write normalized float32 audio safely to a WAV file.

    Applies optional peak normalization and strict clipping to ``[-1.0, 1.0]``
    before encoding so integer formats never wrap around or overflow.
    """
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive number, got {sample_rate}")

    out_sr = max(1, int(round(sample_rate)))
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Audio array must be 1D or 2D, got shape {arr.shape}")

    if normalize:
        arr = normalize_audio(arr, target_peak=target_peak, only_if_clipping=False)

    clipped = np.clip(arr, -1.0, 1.0)

    if subtype == "int16":
        encoded = np.round(clipped * _INT16_MAX).astype(np.int16)
    elif subtype == "int32":
        encoded = np.round(clipped * _INT32_MAX).astype(np.int32)
    elif subtype == "float32":
        encoded = clipped.astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported subtype '{subtype}'. Expected 'int16', 'int32', or 'float32'."
        )

    dest_path = Path(dest)
    if dest_path.parent and not dest_path.parent.exists():
        dest_path.parent.mkdir(parents=True, exist_ok=True)

    wavfile.write(dest_path, out_sr, encoded)
    return dest_path


def normalize_audio(
    audio: np.ndarray,
    target_peak: float = 0.99,
    *,
    only_if_clipping: bool = False,
) -> np.ndarray:
    """Peak-normalize a float32 audio array to ``target_peak``.

    When ``only_if_clipping=True``, audio is scaled down only if its absolute
    peak exceeds ``target_peak`` (avoiding unnecessary gain boost on quiet audio).
    """
    if not math.isfinite(target_peak) or not (0.0 < target_peak <= 1.0):
        raise ValueError(f"target_peak must be in (0, 1], got {target_peak}")

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    peak = float(np.max(np.abs(arr)))
    if peak == 0.0:
        return arr.copy()
    if only_if_clipping and peak <= target_peak:
        return arr.copy()

    return (arr * np.float32(target_peak / peak)).astype(np.float32)


def _channel_count(audio: np.ndarray) -> int:
    if audio.ndim == 1:
        return 1
    if audio.ndim == 2:
        return int(audio.shape[1])
    raise ValueError(f"Audio array must be 1D or 2D, got shape {audio.shape}")


def _to_channels(audio: np.ndarray, target_channels: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    channels = _channel_count(arr)
    if channels == target_channels:
        if target_channels == 1 and arr.ndim == 2:
            return arr[:, 0].copy()
        return arr.copy()
    if channels == 1:
        mono = arr[:, 0] if arr.ndim == 2 else arr
        return np.repeat(mono[:, np.newaxis], target_channels, axis=1).astype(
            np.float32
        )
    raise ValueError(
        f"Cannot convert audio with {channels} channels to {target_channels} channels."
    )


def align_channels(
    audio1: np.ndarray, audio2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Align channel layouts between two audio arrays.

    If one track is mono and the other is multi-channel (e.g., stereo), the
    mono track is duplicated across all channels so they can be mixed cleanly.
    """
    aligned = _align_channel_list([audio1, audio2])
    return aligned[0], aligned[1]


def _align_channel_list(audios: Sequence[np.ndarray]) -> list[np.ndarray]:
    counts = [_channel_count(a) for a in audios]
    non_mono = {c for c in counts if c > 1}
    if len(non_mono) > 1:
        raise ValueError(
            f"Incompatible multi-channel layouts: {sorted(non_mono)} channels."
        )
    target = next(iter(non_mono)) if non_mono else 1
    return [_to_channels(a, target) for a in audios]


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio from ``orig_sr`` to ``target_sr`` using SciPy DSP filters."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(
            f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}"
        )

    arr = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or arr.shape[0] == 0:
        return arr.copy()

    orig_i = int(orig_sr)
    target_i = int(target_sr)
    gcd = math.gcd(orig_i, target_i)
    up = target_i // gcd
    down = orig_i // gcd

    if max(up, down) <= 1000:
        resampled = resample_poly(arr, up, down, axis=0)
    else:
        num_samples = max(1, int(round(arr.shape[0] * (target_i / orig_i))))
        resampled = resample(arr, num_samples, axis=0)

    return np.asarray(resampled, dtype=np.float32)


def _fade_envelope(length: int, curve: FadeCurve) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=np.float32)
    if length == 1:
        return np.array([0.0], dtype=np.float32)

    t = np.linspace(0.0, 1.0, length, dtype=np.float32)
    if curve == "linear":
        return t
    if curve == "cosine":
        return (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)
    if curve == "exponential":
        return (t * t).astype(np.float32)
    raise ValueError(
        f"Unsupported fade curve '{curve}'. Expected 'linear', 'cosine', or 'exponential'."
    )


def apply_fade(
    audio: np.ndarray,
    sample_rate: int,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    *,
    curve: FadeCurve = "linear",
) -> np.ndarray:
    """Apply fade-in and/or fade-out envelopes (in seconds) to an audio array."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if fade_in < 0 or fade_out < 0:
        raise ValueError(
            f"Fade durations must be non-negative, got fade_in={fade_in}, fade_out={fade_out}"
        )
    if curve not in ("linear", "cosine", "exponential"):
        raise ValueError(
            f"Unsupported fade curve '{curve}'. Expected 'linear', 'cosine', or 'exponential'."
        )

    arr = np.array(audio, dtype=np.float32, copy=True)
    n_samples = arr.shape[0]
    if n_samples == 0:
        return arr

    if fade_in > 0:
        in_samples = min(int(round(fade_in * sample_rate)), n_samples)
        if in_samples > 0:
            env = _fade_envelope(in_samples, curve)
            if arr.ndim == 2:
                env = env[:, np.newaxis]
            arr[:in_samples] *= env

    if fade_out > 0:
        out_samples = min(int(round(fade_out * sample_rate)), n_samples)
        if out_samples > 0:
            env = _fade_envelope(out_samples, curve)[::-1]
            if arr.ndim == 2:
                env = env[:, np.newaxis]
            arr[n_samples - out_samples :] *= env

    return arr


def loud(
    source1: PathLike,
    amp: float = 1.0,
    dest: PathLike | None = None,
    *,
    db: float | None = None,
    normalize: bool = False,
    clip: bool = True,
) -> tuple[int, np.ndarray]:
    """Scale the amplitude (volume) of a WAV file without integer overflow.

    Parameters
    ----------
    source1:
        Path to the input WAV file.
    amp:
        Linear amplitude multiplier (e.g., ``1.5`` boosts volume by 50%,
        ``0.5`` halves volume). Ignored if ``db`` is provided.
    dest:
        Optional output WAV file path. When provided, the processed audio is
        written safely as 16-bit PCM WAV.
    db:
        Optional gain adjustment in decibels (e.g., ``+6.0`` or ``-3.0``).
        Overrides ``amp`` when set.
    normalize:
        If ``True``, peak-normalize output to ``0.99`` full scale.
    clip:
        If ``True`` (default), clamp samples to ``[-1.0, 1.0]``.

    Returns
    -------
    tuple[int, np.ndarray]
        ``(sample_rate, processed_float32_audio)``.
    """
    scale = float(10.0 ** (db / 20.0)) if db is not None else float(amp)
    if not math.isfinite(scale):
        raise ValueError(f"Gain factor must be finite, got {scale}")

    sr, audio = read_wav(source1)
    scaled = (audio * np.float32(scale)).astype(np.float32)

    if normalize:
        scaled = normalize_audio(scaled, target_peak=0.99, only_if_clipping=False)
    if clip:
        scaled = np.clip(scaled, -1.0, 1.0)

    if dest is not None:
        write_wav(dest, sr, scaled)

    return sr, scaled


def gain(
    source: PathLike,
    dest: PathLike | None = None,
    *,
    amp: float | None = None,
    db: float | None = None,
    normalize: bool = False,
    clip: bool = True,
) -> tuple[int, np.ndarray]:
    """Adjust the gain of a WAV file by a linear factor or decibel offset.

    Modern alias for :func:`loud` that validates mutually exclusive ``amp`` and
    ``db`` arguments.
    """
    if amp is not None and db is not None:
        raise ValueError("Specify either 'amp' or 'db', not both.")
    factor = 1.0 if amp is None else amp
    return loud(source, amp=factor, dest=dest, db=db, normalize=normalize, clip=clip)


def fade(
    source: PathLike,
    dest: PathLike | None = None,
    *,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    curve: FadeCurve = "linear",
) -> tuple[int, np.ndarray]:
    """Apply fade-in and/or fade-out to a WAV file."""
    sr, audio = read_wav(source)
    faded = apply_fade(audio, sr, fade_in=fade_in, fade_out=fade_out, curve=curve)
    if dest is not None:
        write_wav(dest, sr, faded)
    return sr, faded


def mix_tracks(
    sources: Sequence[PathLike],
    dest: PathLike | None = None,
    *,
    weights: Sequence[float] | None = None,
    freq: float = 1.0,
    normalize: bool = True,
    length_mode: LengthMode = "pad",
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    target_sr: int | None = None,
) -> tuple[int, np.ndarray]:
    """Mix two or more WAV files into a single output track.

    Automatically resamples mismatched sample rates, aligns mono and stereo
    channel layouts, aligns track durations (padding or truncating), applies
    optional fades, and prevents clipping via safe float32 normalization.
    """
    if len(sources) < 2:
        raise ValueError("mix_tracks requires at least two audio sources.")
    if not math.isfinite(freq) or freq <= 0:
        raise ValueError(f"freq must be a positive finite number, got {freq}")
    if length_mode not in ("pad", "truncate"):
        raise ValueError(
            f"Unsupported length_mode '{length_mode}'. Expected 'pad' or 'truncate'."
        )

    if weights is None:
        weight_list = [1.0] * len(sources)
    else:
        if len(weights) != len(sources):
            raise ValueError(
                f"Expected {len(sources)} weights to match sources, got {len(weights)}."
            )
        weight_list = [float(w) for w in weights]
        if any(not math.isfinite(w) for w in weight_list):
            raise ValueError(f"All weights must be finite numbers, got {weight_list}")

    loaded = [read_wav(src) for src in sources]
    ref_sr = int(target_sr) if target_sr is not None else loaded[0][0]
    if ref_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {ref_sr}")

    resampled = [
        resample_audio(audio, sr, ref_sr) if sr != ref_sr else audio
        for sr, audio in loaded
    ]
    aligned = _align_channel_list(resampled)

    lengths = [a.shape[0] for a in aligned]
    if length_mode == "pad":
        target_len = max(lengths)
        sized: list[np.ndarray] = []
        for arr in aligned:
            pad_amount = target_len - arr.shape[0]
            if pad_amount > 0:
                pad_width = (
                    ((0, pad_amount),) if arr.ndim == 1 else ((0, pad_amount), (0, 0))
                )
                arr = np.pad(arr, pad_width, mode="constant", constant_values=0.0)
            sized.append(arr)
    else:
        target_len = min(lengths)
        sized = [arr[:target_len] for arr in aligned]

    accumulator = np.zeros_like(sized[0], dtype=np.float64)
    for weight, arr in zip(weight_list, sized):
        accumulator += weight * arr.astype(np.float64)
    mixed = accumulator.astype(np.float32)

    if fade_in > 0 or fade_out > 0:
        mixed = apply_fade(mixed, ref_sr, fade_in=fade_in, fade_out=fade_out)

    if normalize:
        mixed = normalize_audio(mixed, target_peak=0.99, only_if_clipping=True)

    mixed = np.clip(mixed, -1.0, 1.0)
    out_sr = max(1, int(round(ref_sr * freq)))

    if dest is not None:
        write_wav(dest, out_sr, mixed)

    return out_sr, mixed


def mix(
    source1: PathLike,
    source2: PathLike,
    dest: PathLike | None = None,
    amp: float = 1.0,
    freq: float = 1.0,
    *,
    amp1: float = 1.0,
    normalize: bool = True,
    length_mode: LengthMode = "pad",
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    target_sr: int | None = None,
) -> tuple[int, np.ndarray]:
    """Mix two WAV files together with vectorized float32 DSP.

    Parameters
    ----------
    source1:
        Path to the primary WAV file.
    source2:
        Path to the secondary WAV file.
    dest:
        Optional output WAV file path.
    amp:
        Linear gain multiplier applied to ``source2`` (default ``1.0``).
    freq:
        Output sample-rate multiplier for tempo/pitch scaling (default ``1.0``).
    amp1:
        Linear gain multiplier applied to ``source1`` (default ``1.0``).
    normalize:
        When ``True`` (default), automatically peak-normalizes if the sum would
        exceed full scale, preventing clipping.
    length_mode:
        ``"pad"`` (default) zero-pads the shorter track; ``"truncate"`` trims
        the longer track to match the shorter one.
    fade_in:
        Optional fade-in duration in seconds applied to the mixed output.
    fade_out:
        Optional fade-out duration in seconds applied to the mixed output.
    target_sr:
        Optional explicit sample rate to resample both inputs to before mixing.

    Returns
    -------
    tuple[int, np.ndarray]
        ``(output_sample_rate, mixed_float32_audio)``.
    """
    return mix_tracks(
        [source1, source2],
        dest=dest,
        weights=[amp1, amp],
        freq=freq,
        normalize=normalize,
        length_mode=length_mode,
        fade_in=fade_in,
        fade_out=fade_out,
        target_sr=target_sr,
    )


def get_info(source: PathLike) -> AudioInfo:
    """Inspect a WAV file and return metadata and signal level statistics."""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    sample_rate, raw = wavfile.read(path)
    raw_arr = np.asarray(raw)
    audio = _raw_to_float32(raw_arr)
    channels = _channel_count(audio)
    num_frames = int(audio.shape[0])
    duration = float(num_frames / sample_rate) if sample_rate > 0 else 0.0
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size > 0 else 0.0

    return AudioInfo(
        path=str(path),
        sample_rate=int(sample_rate),
        channels=channels,
        num_frames=num_frames,
        duration_seconds=duration,
        dtype=str(raw_arr.dtype),
        peak=peak,
        rms=rms,
    )
