"""DjPython: Vectorized WAV audio mixing and DSP utilities."""

from djpython.mixer import (
    AudioInfo,
    align_channels,
    apply_fade,
    fade,
    gain,
    get_info,
    loud,
    mix,
    mix_tracks,
    normalize_audio,
    read_wav,
    resample_audio,
    write_wav,
)

__version__ = "0.1.0"

__all__ = [
    "AudioInfo",
    "__version__",
    "align_channels",
    "apply_fade",
    "fade",
    "gain",
    "get_info",
    "loud",
    "mix",
    "mix_tracks",
    "normalize_audio",
    "read_wav",
    "resample_audio",
    "write_wav",
]
