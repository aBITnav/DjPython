# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Comprehensive tests for djpython DSP engine and CLI using synthetic WAV fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

import djpython
from djpython import (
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
from djpython.cli import main as cli_main


def make_sine_wav(
    path: Path,
    *,
    freq_hz: float = 440.0,
    duration: float = 0.5,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
    channels: int = 1,
    dtype: str = "int16",
) -> Path:
    """Synthesize a deterministic sine-wave WAV file for testing."""
    num_samples = int(round(duration * sample_rate))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    mono = amplitude * np.sin(2.0 * np.pi * freq_hz * t)

    if channels > 1:
        # Slight phase offset on subsequent channels to distinguish stereo content.
        cols = [
            amplitude * np.sin(2.0 * np.pi * freq_hz * t + ch * 0.25)
            for ch in range(channels)
        ]
        signal = np.stack(cols, axis=1)
    else:
        signal = mono

    if dtype == "int16":
        data = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16)
    elif dtype == "int32":
        data = np.round(np.clip(signal, -1.0, 1.0) * 2147483647.0).astype(np.int32)
    elif dtype == "uint8":
        data = np.round((np.clip(signal, -1.0, 1.0) * 127.0) + 128.0).astype(np.uint8)
    elif dtype == "float32":
        data = signal.astype(np.float32)
    else:
        raise ValueError(f"Unsupported test dtype: {dtype}")

    wavfile.write(path, sample_rate, data)
    return path


class TestReadWriteAndFormats:
    @pytest.mark.parametrize("dtype", ["int16", "int32", "uint8", "float32"])
    def test_read_wav_normalizes_all_supported_dtypes(
        self, tmp_path: Path, dtype: str
    ) -> None:
        wav_path = make_sine_wav(tmp_path / f"tone_{dtype}.wav", amplitude=0.6, dtype=dtype)
        sr, audio = read_wav(wav_path)
        assert sr == 16000
        assert audio.dtype == np.float32
        assert audio.ndim == 1
        assert np.max(np.abs(audio)) == pytest.approx(0.6, abs=0.02)

    def test_read_wav_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_wav(tmp_path / "does_not_exist.wav")

    def test_write_wav_clips_without_int16_wraparound(self, tmp_path: Path) -> None:
        # Values well above +1.0 and below -1.0 must saturate cleanly, never wrap.
        hot = np.array([2.5, 1.5, 0.0, -1.5, -3.0], dtype=np.float32)
        out = write_wav(tmp_path / "clipped.wav", 8000, hot)
        sr, raw = wavfile.read(out)
        assert sr == 8000
        assert raw.dtype == np.int16
        assert raw[0] == 32767
        assert raw[1] == 32767
        assert raw[2] == 0
        assert raw[3] == -32767
        assert raw[4] == -32767

    def test_write_wav_validates_inputs(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="positive"):
            write_wav(tmp_path / "bad.wav", 0, np.zeros(10, dtype=np.float32))
        with pytest.raises(ValueError, match="1D or 2D"):
            write_wav(tmp_path / "bad3d.wav", 8000, np.zeros((2, 2, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="Unsupported subtype"):
            write_wav(
                tmp_path / "bad_sub.wav",
                8000,
                np.zeros(10, dtype=np.float32),
                subtype="int64",  # type: ignore[arg-type]
            )


class TestDSPPrimitives:
    def test_normalize_audio_peak_and_silence(self) -> None:
        signal = np.array([0.0, 0.25, -0.5, 0.25], dtype=np.float32)
        norm = normalize_audio(signal, target_peak=0.95)
        assert np.max(np.abs(norm)) == pytest.approx(0.95, abs=1e-5)

        # only_if_clipping leaves quiet signal unchanged
        unchanged = normalize_audio(signal, target_peak=0.95, only_if_clipping=True)
        np.testing.assert_allclose(unchanged, signal)

        # Silent signal must not produce NaNs
        silence = np.zeros(64, dtype=np.float32)
        out_silence = normalize_audio(silence)
        assert np.all(out_silence == 0.0)
        assert not np.any(np.isnan(out_silence))

    def test_align_channels_mono_and_stereo(self) -> None:
        mono = np.linspace(-0.5, 0.5, 100, dtype=np.float32)
        stereo = np.stack([mono, -mono], axis=1)

        a1, a2 = align_channels(mono, stereo)
        assert a1.shape == (100, 2)
        assert a2.shape == (100, 2)
        np.testing.assert_allclose(a1[:, 0], mono)
        np.testing.assert_allclose(a1[:, 1], mono)

    def test_align_channels_rejects_incompatible_multichannel(self) -> None:
        stereo = np.zeros((32, 2), dtype=np.float32)
        surround = np.zeros((32, 6), dtype=np.float32)
        with pytest.raises(ValueError, match="Incompatible multi-channel"):
            align_channels(stereo, surround)

    def test_resample_audio_changes_length_proportionally(self) -> None:
        sr_orig = 16000
        sr_target = 48000
        t = np.arange(sr_orig // 2, dtype=np.float32) / sr_orig
        tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

        upsampled = resample_audio(tone, sr_orig, sr_target)
        assert upsampled.dtype == np.float32
        assert abs(len(upsampled) - sr_target // 2) <= 2
        assert np.max(np.abs(upsampled)) == pytest.approx(0.5, abs=0.05)

    @pytest.mark.parametrize("curve", ["linear", "cosine", "exponential"])
    def test_apply_fade_shapes(self, curve: str) -> None:
        sr = 8000
        ones = np.ones(sr, dtype=np.float32)
        faded = apply_fade(ones, sr, fade_in=0.25, fade_out=0.25, curve=curve)  # type: ignore[arg-type]
        assert faded[0] == pytest.approx(0.0, abs=1e-6)
        assert faded[-1] == pytest.approx(0.0, abs=1e-6)
        # Middle section untouched
        assert faded[sr // 2] == pytest.approx(1.0, abs=1e-6)
        # Monotonically increasing during fade-in
        assert np.all(np.diff(faded[:2000]) >= -1e-6)
        # Monotonically decreasing during fade-out
        assert np.all(np.diff(faded[-2000:]) <= 1e-6)

    def test_apply_fade_stereo_and_longer_than_clip(self) -> None:
        sr = 4000
        stereo = np.ones((1000, 2), dtype=np.float32)
        faded = apply_fade(stereo, sr, fade_in=1.0, fade_out=1.0)
        assert faded.shape == (1000, 2)
        assert np.allclose(faded[0], 0.0)
        assert np.allclose(faded[-1], 0.0)


class TestLoudGainFadeAndMix:
    def test_loud_scales_and_prevents_int16_overflow(self, tmp_path: Path) -> None:
        src = make_sine_wav(tmp_path / "src.wav", amplitude=0.6)
        dest = tmp_path / "loud.wav"

        # 3x gain on 0.6 amplitude -> 1.8 peak; old int16 loop wrapped around!
        sr, scaled = loud(src, amp=3.0, dest=dest)
        assert sr == 16000
        assert dest.is_file()
        assert np.max(np.abs(scaled)) <= 1.0

        # Verify written WAV has same polarity as source (no wraparound sign flips!)
        _, orig = read_wav(src)
        _, written = read_wav(dest)
        mask = np.abs(orig) > 0.1
        assert np.all(np.sign(written[mask]) == np.sign(orig[mask]))

    def test_gain_db_and_mutually_exclusive_args(self, tmp_path: Path) -> None:
        src = make_sine_wav(tmp_path / "src.wav", amplitude=0.25)
        dest = tmp_path / "plus6db.wav"

        sr, boosted = gain(src, dest=dest, db=6.0206)
        assert sr == 16000
        assert np.max(np.abs(boosted)) == pytest.approx(0.5, abs=0.02)

        with pytest.raises(ValueError, match="not both"):
            gain(src, amp=1.5, db=3.0)

    def test_mix_two_tracks_prevents_clipping_and_supports_freq(self, tmp_path: Path) -> None:
        s1 = make_sine_wav(tmp_path / "s1.wav", freq_hz=440.0, amplitude=0.8, duration=0.5)
        s2 = make_sine_wav(tmp_path / "s2.wav", freq_hz=660.0, amplitude=0.8, duration=0.5)
        dest = tmp_path / "mixed.wav"

        out_sr, mixed = mix(s1, s2, dest, amp=1.0, freq=1.25)
        assert out_sr == 20000
        assert dest.is_file()
        assert np.max(np.abs(mixed)) == pytest.approx(0.99, abs=0.01)

        written_sr, written_audio = read_wav(dest)
        assert written_sr == 20000
        assert len(written_audio) == len(mixed)

    def test_mix_handles_mismatched_sample_rates_channels_and_lengths(
        self, tmp_path: Path
    ) -> None:
        # Track 1: mono, 16 kHz, 0.5s
        s1 = make_sine_wav(
            tmp_path / "mono_16k.wav",
            freq_hz=440.0,
            sample_rate=16000,
            duration=0.5,
            channels=1,
            amplitude=0.4,
        )
        # Track 2: stereo, 22050 Hz, 0.25s
        s2 = make_sine_wav(
            tmp_path / "stereo_22k.wav",
            freq_hz=880.0,
            sample_rate=22050,
            duration=0.25,
            channels=2,
            amplitude=0.4,
        )

        # Pad mode preserves full 0.5s duration in stereo at 16 kHz
        sr_pad, audio_pad = mix(s1, s2, length_mode="pad")
        assert sr_pad == 16000
        assert audio_pad.shape == (8000, 2)

        # Truncate mode trims to the shorter (~0.25s) track
        sr_trunc, audio_trunc = mix(s1, s2, length_mode="truncate")
        assert sr_trunc == 16000
        assert audio_trunc.ndim == 2
        assert audio_trunc.shape[1] == 2
        assert abs(audio_trunc.shape[0] - 4000) <= 2

    def test_mix_tracks_three_sources_with_fade(self, tmp_path: Path) -> None:
        s1 = make_sine_wav(tmp_path / "a.wav", freq_hz=261.63, amplitude=0.4)
        s2 = make_sine_wav(tmp_path / "b.wav", freq_hz=329.63, amplitude=0.4)
        s3 = make_sine_wav(tmp_path / "c.wav", freq_hz=392.00, amplitude=0.4)
        dest = tmp_path / "chord.wav"

        sr, chord = mix_tracks(
            [s1, s2, s3],
            dest=dest,
            weights=[1.0, 0.8, 0.6],
            fade_in=0.1,
            fade_out=0.1,
        )
        assert sr == 16000
        assert dest.is_file()
        assert chord[0] == pytest.approx(0.0, abs=1e-5)
        assert chord[-1] == pytest.approx(0.0, abs=1e-5)
        assert np.max(np.abs(chord)) <= 1.0

    def test_fade_file_roundtrip(self, tmp_path: Path) -> None:
        src = make_sine_wav(tmp_path / "tone.wav", amplitude=0.7, duration=0.5)
        dest = tmp_path / "faded.wav"
        sr, faded = fade(src, dest=dest, fade_in=0.1, fade_out=0.1, curve="cosine")
        assert sr == 16000
        assert dest.is_file()
        assert abs(faded[0]) < 1e-5
        assert abs(faded[-1]) < 1e-5

    def test_get_info(self, tmp_path: Path) -> None:
        src = make_sine_wav(
            tmp_path / "stereo.wav",
            sample_rate=24000,
            duration=0.5,
            channels=2,
            amplitude=0.5,
        )
        info = get_info(src)
        assert isinstance(info, AudioInfo)
        assert info.sample_rate == 24000
        assert info.channels == 2
        assert info.num_frames == 12000
        assert info.duration_seconds == pytest.approx(0.5, abs=1e-4)
        assert info.dtype == "int16"
        assert info.peak == pytest.approx(0.5, abs=0.01)
        assert info.rms == pytest.approx(0.5 / np.sqrt(2.0), abs=0.02)


class TestCLI:
    def test_cli_mix_gain_loud_fade_info(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        s1 = make_sine_wav(tmp_path / "t1.wav", freq_hz=440.0, amplitude=0.5)
        s2 = make_sine_wav(tmp_path / "t2.wav", freq_hz=554.37, amplitude=0.5)
        mixed_out = tmp_path / "cli_mix.wav"
        gain_out = tmp_path / "cli_gain.wav"
        loud_out = tmp_path / "cli_loud.wav"
        fade_out = tmp_path / "cli_fade.wav"

        # mix
        assert cli_main(["mix", str(s1), str(s2), "-o", str(mixed_out), "--amp", "0.8"]) == 0
        assert mixed_out.is_file()

        # gain
        assert cli_main(["gain", str(mixed_out), "-o", str(gain_out), "--db", "-3.0"]) == 0
        assert gain_out.is_file()

        # loud alias
        assert cli_main(["loud", str(mixed_out), "-o", str(loud_out), "--amp", "1.2"]) == 0
        assert loud_out.is_file()

        # fade
        assert (
            cli_main(
                [
                    "fade",
                    str(gain_out),
                    "-o",
                    str(fade_out),
                    "--fade-in",
                    "0.05",
                    "--fade-out",
                    "0.05",
                    "--curve",
                    "cosine",
                ]
            )
            == 0
        )
        assert fade_out.is_file()

        # info --json
        capsys.readouterr()
        assert cli_main(["info", str(fade_out), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["sample_rate"] == 16000
        assert payload["channels"] == 1
        assert payload["duration_seconds"] == pytest.approx(0.5, abs=1e-3)

    def test_cli_error_on_missing_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = cli_main(["info", str(tmp_path / "missing.wav")])
        assert rc == 1
        assert "Error:" in capsys.readouterr().err

    def test_package_exports_and_version(self) -> None:
        assert djpython.__version__ == "0.1.0"
        for name in ("mix", "mix_tracks", "loud", "gain", "fade", "get_info"):
            assert hasattr(djpython, name)
