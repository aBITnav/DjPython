# DjPython

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DjPython** is a lightweight, vectorized Python library and CLI for WAV audio mixing, volume/gain scaling, fade envelopes, resampling, and audio inspection — powered by NumPy and SciPy.

## Features

- **Vectorized `float32` DSP**: Fast NumPy processing with safe peak normalization and `[-1.0, 1.0]` clipping so 16-bit PCM output never overflows or wraps around.
- **Multi-track & Dual-track Mixing**: Mix two WAV tracks with `mix()` or N tracks with `mix_tracks()`, with per-track weights and playback speed (`freq`) scaling.
- **Automatic Compatibility Handling**:
  - Resamples inputs with mismatched sample rates via SciPy polyphase filtering (`resample_poly`).
  - Aligns mono and stereo/multi-channel layouts automatically.
  - Supports both zero-padding (`length_mode="pad"`) and trimming (`length_mode="truncate"`) when track durations differ.
- **Gain & Loudness Control**: Adjust volume via linear multiplier (`amp`) or decibels (`db`) with optional peak normalization.
- **Fade Envelopes**: Apply `linear`, `cosine`, or `exponential` fade-in and fade-out curves.
- **Audio Inspection**: Query sample rate, channel count, frame count, duration, sample dtype, peak level, and RMS level via `get_info()` or `djpython info`.
- **Command-Line Interface**: Installed as `djpython` (and runnable via `python -m djpython`).

## Installation

Requires Python 3.9+.

```bash
pip install .
```

For local development with tests:

```bash
pip install -e ".[dev]"
```

## Python API Examples

### Mix two WAV files

```python
import djpython

# Mix track1 and track2 (secondary track at 70% gain, 0.5s fade-in/out)
sr, audio = djpython.mix(
    "track1.wav",
    "track2.wav",
    dest="remix.wav",
    amp=0.7,
    freq=1.0,
    fade_in=0.5,
    fade_out=1.0,
)
```

### Mix three or more WAV files

```python
from djpython import mix_tracks

sr, audio = mix_tracks(
    ["drums.wav", "bass.wav", "vocals.wav"],
    dest="master.wav",
    weights=[0.9, 0.8, 1.0],
    length_mode="pad",
)
```

### Adjust volume (linear or dB)

```python
from djpython import gain, loud

# Linear gain (backward-compatible loud() helper)
loud("input.wav", amp=1.5, dest="louder.wav")

# Decibel gain with peak normalization
gain("input.wav", dest="boosted.wav", db=6.0, normalize=True)
```

### Apply fade-in and fade-out

```python
from djpython import fade

fade("input.wav", dest="smooth.wav", fade_in=1.5, fade_out=2.0, curve="cosine")
```

### Inspect WAV metadata and levels

```python
from djpython import get_info

info = get_info("remix.wav")
print(f"{info.sample_rate} Hz, {info.channels} ch, {info.duration_seconds:.2f}s, peak={info.peak:.3f}")
```

## CLI Usage

```bash
# Mix two or more WAV files
djpython mix track1.wav track2.wav -o remix.wav --amp 0.8 --fade-in 0.5 --fade-out 1.0

# Mix three tracks with explicit weights and truncate to shortest duration
djpython mix a.wav b.wav c.wav -o trio.wav --weights 1.0 0.7 0.5 --mode truncate

# Adjust gain (either `gain` or `loud` subcommand)
djpython gain input.wav -o louder.wav --db 3.5
djpython loud input.wav -o quieter.wav --amp 0.5

# Apply fade-in / fade-out
djpython fade input.wav -o faded.wav --fade-in 1.0 --fade-out 1.5 --curve cosine

# Inspect WAV file metadata (human-readable or JSON)
djpython info remix.wav
djpython info remix.wav --json
```

## Running Tests

Tests synthesize sine-wave WAV fixtures programmatically in temporary directories (no external audio assets required):

```bash
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE) for details.
