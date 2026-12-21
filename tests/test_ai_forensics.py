# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Zero-dependency test suite for DjPython v2.0 AI, DSP, Embeddings, Forensics, MCP & CLI."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import struct
import tempfile
import unittest

import djpython
from djpython.ai_providers import understand_audio
from djpython.batch import audit_directory
from djpython.cli import main as cli_main
from djpython.diarization import diarize_audio
from djpython.dsp import (
    AudioBuffer,
    available_decoders,
    highpass_filter,
    load_audio,
    load_wav,
    lowpass_filter,
    normalize_lufs_approx,
    save_audio,
    save_wav,
    trim_silence,
    voice_activity_segments,
)
from djpython.embeddings import (
    AudioVectorIndex,
    compare_audio,
    cosine_similarity,
    embed_audio,
    fingerprint_audio,
    fingerprint_similarity,
)
from djpython.forensics import audit_audio, extract_audio_metadata
from djpython.insights import analyze_audio
from djpython.mcp_server import handle_rpc_request
from djpython.watermark import sign_audio, verify_audio


def _make_clean_voice(sr: int = 16000, duration: float = 3.0, seed: int = 42) -> AudioBuffer:
    """Synthesize an organic voiced-like harmonic signal with subtle vibrato & steady room floor."""
    rng = random.Random(seed)
    n = int(sr * duration)
    samples = []
    phase = 0.0
    for i in range(n):
        t = i / float(sr)
        # Organic vibrato (4.5 Hz) around 180 Hz
        f0 = 180.0 + 4.5 * math.sin(2.0 * math.pi * 4.5 * t)
        phase += 2.0 * math.pi * f0 / float(sr)
        # Gentle phrase envelope so audio is clearly active throughout
        env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 1.2 * t)
        voice = (
            0.35 * math.sin(phase)
            + 0.22 * math.sin(2.0 * phase)
            + 0.14 * math.sin(3.0 * phase)
            + 0.08 * math.sin(5.0 * phase)
            + 0.04 * math.sin(9.0 * phase)
        ) * env
        # Steady low room ambience (~ -50 dB)
        noise = rng.uniform(-0.0025, 0.0025)
        samples.append(max(-0.95, min(0.95, voice + noise)))
    return AudioBuffer(samples=samples, sample_rate=sr, channels=1)


def _make_broadband_noise(sr: int = 16000, duration: float = 2.0, seed: int = 99) -> AudioBuffer:
    rng = random.Random(seed)
    n = int(sr * duration)
    samples = [rng.uniform(-0.25, 0.25) for _ in range(n)]
    return AudioBuffer(samples=samples, sample_rate=sr, channels=1)


def _make_spliced_audio(sr: int = 16000, duration: float = 3.0, splice_at: float = 1.5) -> AudioBuffer:
    """Clean quiet studio floor before splice_at, sudden loud +24 dB room hiss after splice_at."""
    rng = random.Random(7)
    n = int(sr * duration)
    split = int(sr * splice_at)
    samples = []
    for i in range(n):
        t = i / float(sr)
        # Sparse syllables so quiet 20th-percentile noise floor is clearly exposed
        gate = 1.0 if (int(t * 2) % 2 == 0 and (t % 0.5) < 0.2) else 0.0
        tone = 0.28 * math.sin(2.0 * math.pi * 210.0 * t) * gate
        floor = 0.0008 if i < split else 0.035  # +32 dB noise-floor jump!
        noise = rng.uniform(-floor, floor)
        samples.append(max(-0.95, min(0.95, tone + noise)))
    return AudioBuffer(samples=samples, sample_rate=sr, channels=1)


def _make_fake_lossless_cutoff(sr: int = 44100, duration: float = 2.0) -> AudioBuffer:
    """44.1 kHz WAV whose spectral energy is brick-walled strictly below 4 kHz (simulating low-bitrate MP3 transcode)."""
    n = int(sr * duration)
    freqs = [220.0, 440.0, 880.0, 1320.0, 1760.0, 2400.0, 3100.0]
    samples = []
    for i in range(n):
        t = i / float(sr)
        val = sum(0.08 * math.sin(2.0 * math.pi * f * t) for f in freqs)
        samples.append(val)
    return AudioBuffer(samples=samples, sample_rate=sr, channels=1)


def _make_tampered_synthetic_enf(sr: int = 16000, duration: float = 4.0) -> AudioBuffer:
    """Audio with digital zero-runs, hard clipping, and a broken 60 Hz ENF mains-hum grid."""
    rng = random.Random(123)
    n = int(sr * duration)
    samples = []
    for i in range(n):
        t = i / float(sr)
        # 60 Hz mains hum present in seconds 0..2, abruptly gone in 2..4
        hum = 0.04 * math.sin(2.0 * math.pi * 60.0 * t) if t < 2.0 else 0.0
        # Pure robotic monotone (zero pitch jitter) + tiny noise
        tone = 0.45 * math.sin(2.0 * math.pi * 220.0 * t)
        val = tone + hum + rng.uniform(-0.001, 0.001)
        # Inject hard clipping burst at 0.5s..0.55s
        if 0.5 <= t <= 0.55:
            val = 1.0 if math.sin(2.0 * math.pi * 220.0 * t) >= 0 else -1.0
        samples.append(max(-1.0, min(1.0, val)))

    # Inject multiple exact digital zero-runs (e.g. 200 samples each)
    for offset in (int(sr * 1.0), int(sr * 2.5), int(sr * 3.2)):
        for j in range(offset, min(n, offset + 200)):
            samples[j] = 0.0

    return AudioBuffer(samples=samples, sample_rate=sr, channels=1)


class TestDjPythonV2(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name

        self.clean_path = os.path.join(self.root, "clean.wav")
        self.clean_copy_path = os.path.join(self.root, "clean_copy.wav")
        self.noise_path = os.path.join(self.root, "noise.wav")
        self.spliced_path = os.path.join(self.root, "spliced.wav")
        self.lossy_path = os.path.join(self.root, "lossy_44k.wav")
        self.tampered_path = os.path.join(self.root, "tampered.wav")

        save_wav(self.clean_path, _make_clean_voice(seed=42))
        save_wav(self.clean_copy_path, _make_clean_voice(seed=43))
        save_wav(self.noise_path, _make_broadband_noise())
        save_wav(self.spliced_path, _make_spliced_audio())
        save_wav(self.lossy_path, _make_fake_lossless_cutoff())
        save_wav(self.tampered_path, _make_tampered_synthetic_enf())

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_version_and_exports(self) -> None:
        self.assertEqual(djpython.__version__, "2.2.0")
        self.assertTrue(callable(djpython.analyze_audio))
        self.assertTrue(callable(djpython.audit_audio))
        self.assertTrue(callable(djpython.embed_audio))
        self.assertTrue(callable(djpython.understand_audio))
        self.assertTrue(callable(djpython.load_audio))
        self.assertTrue(callable(djpython.save_audio))
        self.assertTrue(callable(djpython.available_decoders))
        self.assertTrue(callable(djpython.diarize_audio))
        self.assertTrue(callable(djpython.sign_audio))
        self.assertTrue(callable(djpython.verify_audio))
        self.assertTrue(callable(djpython.audit_directory))

    def test_dsp_roundtrip_and_cleanup(self) -> None:
        buf = load_wav(self.clean_path)
        self.assertEqual(buf.sample_rate, 16000)
        self.assertAlmostEqual(buf.duration, 3.0, delta=0.02)

        hp = highpass_filter(buf.samples, buf.sample_rate, cutoff_hz=80.0)
        lp = lowpass_filter(hp, buf.sample_rate, cutoff_hz=6000.0)
        norm = normalize_lufs_approx(lp, target_lufs=-16.0)
        self.assertEqual(len(norm), len(buf.samples))

        # Test silence trimming with padded silence
        padded = [0.0] * 4000 + buf.samples[:8000] + [0.0] * 4000
        trimmed = trim_silence(padded, buf.sample_rate, threshold_db=-40.0)
        self.assertLess(len(trimmed), len(padded))
        self.assertGreater(len(trimmed), 6000)

        segs = voice_activity_segments(padded, buf.sample_rate, threshold_db=-35.0)
        self.assertGreaterEqual(len(segs), 1)

    def test_audio_insights(self) -> None:
        ins = analyze_audio(self.clean_path)
        self.assertGreater(ins.duration_seconds, 2.9)
        self.assertGreater(ins.dominant_pitch_hz, 140.0)
        self.assertLess(ins.dominant_pitch_hz, 230.0)
        self.assertGreaterEqual(ins.quality_score, 50)
        self.assertLessEqual(ins.quality_score, 100)
        self.assertTrue(len(ins.key_insights) >= 2)
        d = ins.to_dict()
        self.assertIn("loudness_lufs_approx", d)
        self.assertIn("estimated_key", d)

    def test_embeddings_similarity_index_and_fingerprints(self) -> None:
        emb_a = embed_audio(self.clean_path)
        emb_b = embed_audio(self.clean_copy_path)
        emb_n = embed_audio(self.noise_path)

        self.assertEqual(emb_a.dimension, 128)
        self.assertEqual(len(emb_a.vector), 128)
        norm_a = math.sqrt(sum(v * v for v in emb_a.vector))
        self.assertAlmostEqual(norm_a, 1.0, places=4)

        sim_same = cosine_similarity(emb_a.vector, emb_b.vector)
        sim_diff = cosine_similarity(emb_a.vector, emb_n.vector)
        self.assertGreater(sim_same, 0.90)
        self.assertGreater(sim_same, sim_diff + 0.15)

        cmp_res = compare_audio(self.clean_path, self.clean_copy_path)
        self.assertGreater(cmp_res["embedding_cosine_similarity"], 0.90)
        self.assertIn("relationship", cmp_res)

        fp_a = fingerprint_audio(self.clean_path)
        fp_b = fingerprint_audio(self.clean_copy_path)
        self.assertGreater(len(fp_a), 5)
        self.assertGreater(fingerprint_similarity(fp_a, fp_b), 0.15)

        # Persistent JSON vector index
        idx = AudioVectorIndex()
        idx.add(self.clean_copy_path, metadata={"tag": "voice"})
        idx.add(self.noise_path, metadata={"tag": "noise"})
        idx_path = os.path.join(self.root, "audio_index.json")
        idx.save(idx_path)

        reloaded = AudioVectorIndex.load(idx_path)
        hits = reloaded.search(self.clean_path, top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["path"], self.clean_copy_path)
        self.assertGreater(hits[0]["similarity"], hits[1]["similarity"])

    def test_forensics_clean_vs_spliced_lossy_tampered(self) -> None:
        clean_rep = audit_audio(self.clean_path)
        self.assertGreaterEqual(clean_rep.authenticity_score, 75)
        self.assertEqual(clean_rep.risk_level, "LOW")

        # Pillar 1: Splice / noise-floor jump near 1.5s
        splice_rep = audit_audio(self.spliced_path)
        self.assertTrue(
            any(abs(ts - 1.5) <= 0.45 for ts in splice_rep.splice_timestamps_s),
            f"Expected splice near 1.5s, got {splice_rep.splice_timestamps_s}",
        )
        self.assertLess(splice_rep.authenticity_score, clean_rep.authenticity_score)

        # Pillar 2: Lossy codec brick-wall cutoff on 44.1 kHz WAV
        lossy_rep = audit_audio(self.lossy_path)
        self.assertTrue(lossy_rep.suspected_lossy_transcode)
        self.assertLess(lossy_rep.estimated_bandwidth_hz, 6000.0)

        # Pillars 3, 4, 5: Digital zero-runs, hard clipping & broken 60 Hz ENF hum
        tampered_rep = audit_audio(self.tampered_path)
        self.assertGreater(tampered_rep.integrity_metrics["digital_zero_runs"], 0)
        self.assertGreater(tampered_rep.integrity_metrics["clipped_samples"], 0)
        self.assertIn(tampered_rep.risk_level, ("MODERATE", "HIGH"))
        self.assertLess(tampered_rep.authenticity_score, 75)
        md = tampered_rep.to_markdown()
        self.assertIn("DjPython Audio Forensics Report", md)

    def test_understand_audio_offline_local(self) -> None:
        res = understand_audio(self.clean_path, provider="local")
        self.assertEqual(res["ai_understanding"]["provider"], "local_acoustic")
        self.assertIn("acoustic_insights", res)
        self.assertIn("forensics", res)
        self.assertIn("executive_summary", res["ai_understanding"])

    def test_mcp_server_rpc_protocol(self) -> None:
        init_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "djpython-mcp")

        list_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "analyze_audio",
                "forensics_audit",
                "embed_audio",
                "compare_audio",
                "search_audio_index",
                "understand_audio",
                "process_audio",
                "convert_audio",
                "supported_formats",
                "diarize_audio",
                "sign_audio",
                "verify_audio",
                "audit_directory",
            },
        )

        call_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "forensics_audit", "arguments": {"path": self.spliced_path}},
            }
        )
        assert call_resp is not None
        self.assertFalse(call_resp["result"]["isError"])
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertIn("authenticity_score", payload)
        self.assertIn("splice_timestamps_s", payload)

    def test_cli_end_to_end(self) -> None:
        def _run_cli(argv: list[str]) -> tuple[int, str]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            return rc, buf.getvalue()

        rc, out = _run_cli(["analyze", self.clean_path, "--agent"])
        self.assertEqual(rc, 0)
        self.assertIn("loudness_lufs_approx", json.loads(out))

        rc, out = _run_cli(["forensics", self.spliced_path, "--agent"])
        self.assertEqual(rc, 0)
        self.assertIn("authenticity_score", json.loads(out))

        rc, out = _run_cli(["forensics", self.spliced_path, "--markdown"])
        self.assertEqual(rc, 0)
        self.assertIn("# DjPython Audio Forensics Report", out)

        rc, out = _run_cli(["embed", self.clean_path])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["dimension"], 128)

        rc, out = _run_cli(["compare", self.clean_path, self.clean_copy_path, "--agent"])
        self.assertEqual(rc, 0)
        self.assertGreater(json.loads(out)["embedding_cosine_similarity"], 0.90)

        idx_file = os.path.join(self.root, "cli_index.json")
        rc, _ = _run_cli(["index", self.root, "-o", idx_file])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(idx_file))

        rc, out = _run_cli(["search", idx_file, self.clean_path, "-k", "3", "--agent"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(json.loads(out)["matches"]), 3)

        rc, out = _run_cli(["understand", self.clean_path, "--provider", "local"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["ai_understanding"]["provider"], "local_acoustic")

        cleaned_out = os.path.join(self.root, "cleaned.wav")
        rc, _ = _run_cli(
            ["process", self.clean_path, "-o", cleaned_out, "--highpass", "80", "--lufs", "-16"]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(cleaned_out))

        rc, out = _run_cli(["info", self.clean_path, "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["sample_rate"], 16000)

        rc, out = _run_cli(["formats", "--agent"])
        self.assertEqual(rc, 0)
        self.assertIn(".wav", json.loads(out)["supported_extensions"])

    def test_multi_format_audio_and_format_aware_forensics(self) -> None:
        # 1. Pure-stdlib IEEE 32-bit float WAV (format tag 3)
        float_wav = os.path.join(self.root, "float32.wav")
        sr = 16000
        samples = [0.4 * math.sin(2.0 * math.pi * 220.0 * i / sr) for i in range(sr)]
        raw_floats = struct.pack(f"<{len(samples)}f", *samples)
        fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, sr, sr * 4, 4, 32)
        data_chunk = struct.pack("<4sI", b"data", len(raw_floats)) + raw_floats
        riff_hdr = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
        with open(float_wav, "wb") as f:
            f.write(riff_hdr + fmt_chunk + data_chunk)

        fbuf = load_audio(float_wav)
        self.assertEqual(fbuf.decoder_used, "stdlib_riff_float")
        self.assertEqual(fbuf.sample_rate, 16000)
        self.assertAlmostEqual(fbuf.duration, 1.0, delta=0.01)

        # 2. Real AIFF, FLAC, M4A (AAC), and CAF round-trips when afconvert or ffmpeg is available
        dec = available_decoders()
        self.assertIn(".wav", dec["supported_extensions"])
        if dec["system_backends"]["afconvert_macos"] or dec["system_backends"]["ffmpeg"]:
            multi_dir = os.path.join(self.root, "multi_lib")
            os.makedirs(multi_dir, exist_ok=True)

            clean_buf = load_audio(self.clean_path)
            aiff_path = save_audio(os.path.join(multi_dir, "clip.aiff"), clean_buf)
            flac_path = save_audio(os.path.join(multi_dir, "clip.flac"), clean_buf)
            m4a_path = save_audio(os.path.join(multi_dir, "clip.m4a"), clean_buf)
            caf_path = save_audio(os.path.join(multi_dir, "clip.caf"), clean_buf)

            for fmt_path, expected_fmt in (
                (aiff_path, "aiff"),
                (flac_path, "flac"),
                (m4a_path, "m4a"),
                (caf_path, "caf"),
            ):
                loaded = load_audio(fmt_path)
                self.assertEqual(loaded.source_format, expected_fmt)
                self.assertAlmostEqual(loaded.duration, 3.0, delta=0.15)
                ins = analyze_audio(fmt_path)
                self.assertEqual(ins.source_format, expected_fmt)

            # Cosine similarity between WAV and M4A/FLAC encodings of the same voice should be high
            cmp_flac = compare_audio(self.clean_path, flac_path)
            self.assertGreater(cmp_flac["embedding_cosine_similarity"], 0.99)
            cmp_m4a = compare_audio(self.clean_path, m4a_path)
            self.assertGreater(cmp_m4a["embedding_cosine_similarity"], 0.90)

            # Multi-format AudioVectorIndex scans all 4 non-WAV formats automatically
            idx = AudioVectorIndex()
            indexed = idx.add_directory(multi_dir)
            self.assertEqual(indexed, 4)

            # Format-aware forensics: native M4A bandwidth ceiling is NOT flagged as fake-lossless transcode
            lossy_buf = _make_fake_lossless_cutoff()
            lossy_m4a = save_audio(os.path.join(self.root, "native_lossy.m4a"), lossy_buf)
            lossy_flac = save_audio(os.path.join(self.root, "fake_lossless.flac"), lossy_buf)
            rep_m4a = audit_audio(lossy_m4a)
            rep_flac = audit_audio(lossy_flac)
            self.assertFalse(rep_m4a.suspected_lossy_transcode)
            self.assertTrue(rep_flac.suspected_lossy_transcode)

            # CLI convert command
            conv_out = os.path.join(self.root, "converted_back.wav")
            buf_io = io.StringIO()
            with contextlib.redirect_stdout(buf_io):
                rc = cli_main(["convert", m4a_path, "-o", conv_out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(conv_out))

    def test_v22_stereo_copymove_metadata_forensics(self) -> None:
        import wave

        sr = 16000
        # 1. Pillar 6: Stereo WAV with an exact-mono splice inserted at 1.2s..1.8s
        stereo_path = os.path.join(self.root, "stereo_mono_splice.wav")
        rng = random.Random(55)
        n = sr * 3
        pcm = bytearray()
        for i in range(n):
            t = i / float(sr)
            if 1.2 <= t <= 1.8:
                m = 0.30 * math.sin(2.0 * math.pi * 210.0 * t) + rng.uniform(-0.02, 0.02)
                lv, rv = m, m
            else:
                lv = 0.25 * math.sin(2.0 * math.pi * 190.0 * t) + rng.uniform(-0.05, 0.05)
                rv = 0.25 * math.sin(2.0 * math.pi * 245.0 * t + 1.1) + rng.uniform(-0.05, 0.05)
            pcm.extend(
                struct.pack(
                    "<hh",
                    max(-32768, min(32767, int(lv * 32767))),
                    max(-32768, min(32767, int(rv * 32767))),
                )
            )
        with wave.open(stereo_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(bytes(pcm))

        srep = audit_audio(stereo_path)
        self.assertTrue(srep.stereo_analysis.get("is_stereo"))
        self.assertTrue(
            len(srep.stereo_analysis.get("mono_splice_timestamps_s", [])) >= 1,
            f"Expected stereo->mono splice, got {srep.stereo_analysis}",
        )

        # 2. Pillar 7: Copy-Move cloned segment (0.30s..0.75s pasted to 1.90s..2.35s)
        rng2 = random.Random(88)
        cm_samples = []
        for i in range(sr * 3):
            t = i / float(sr)
            syll = math.sin(math.pi * ((t % 0.6) / 0.42)) if (t % 0.6) < 0.42 else 0.12
            sweep = 160.0 + 55.0 * math.sin(2.0 * math.pi * 0.9 * t)
            cm_samples.append((0.26 * math.sin(2.0 * math.pi * sweep * t) + 0.12 * rng2.uniform(-1, 1)) * syll)
        src_i, dst_i, clen = int(0.30 * sr), int(1.90 * sr), int(0.45 * sr)
        for k in range(clen):
            cm_samples[dst_i + k] = cm_samples[src_i + k]
        cm_path = os.path.join(self.root, "copymove.wav")
        save_wav(cm_path, cm_samples, sr)
        cm_rep = audit_audio(cm_path)
        self.assertGreaterEqual(len(cm_rep.copy_move_clones), 1)
        self.assertTrue(any(f.category == "copy_move" for f in cm_rep.findings))

        # 3. Pillar 8: Container RIFF LIST/INFO software tag inspection
        meta_path = os.path.join(self.root, "tagged_elevenlabs.wav")
        save_wav(meta_path, _make_clean_voice(duration=1.2))
        with open(meta_path, "rb") as fh_r:
            raw = bytearray(fh_r.read())
        sw_bytes = b"ElevenLabs Voice Studio\x00"
        if len(sw_bytes) & 1:
            sw_bytes += b"\x00"
        isft = b"ISFT" + struct.pack("<I", len(sw_bytes)) + sw_bytes
        list_chunk = b"LIST" + struct.pack("<I", 4 + len(isft)) + b"INFO" + isft
        raw.extend(list_chunk)
        struct.pack_into("<I", raw, 4, len(raw) - 8)
        with open(meta_path, "wb") as fh:
            fh.write(raw)
        meta = extract_audio_metadata(meta_path)
        self.assertIn("ElevenLabs", meta.get("software", ""))
        mrep = audit_audio(meta_path)
        self.assertTrue(any(f.category == "metadata" and f.severity == "high" for f in mrep.findings))

    def test_v22_diarization_audio_rag_watermark_and_batch(self) -> None:
        sr = 16000
        # 1. Offline 2-speaker diarization + per-speaker synthetic screening
        rng = random.Random(101)
        n = int(sr * 4.4)
        dsamp = []
        turns_spec = [
            (0.15, 1.05, 132.0, False),
            (1.25, 2.15, 255.0, True),
            (2.35, 3.15, 136.0, False),
            (3.35, 4.20, 252.0, True),
        ]
        phase_org = 0.0
        for i in range(n):
            t = i / float(sr)
            val = rng.uniform(-0.001, 0.001)
            for s, e, f0, is_syn in turns_spec:
                if s <= t <= e:
                    if is_syn:
                        if s + 0.35 <= t <= s + 0.42:
                            val = 0.0
                        else:
                            val = 0.34 * math.sin(2.0 * math.pi * f0 * t) + 0.15 * math.sin(4.0 * math.pi * f0 * t)
                    else:
                        f_inst = f0 * (1.0 + 0.025 * math.sin(2.0 * math.pi * 4.8 * t))
                        phase_org += 2.0 * math.pi * f_inst / float(sr)
                        val = (
                            0.30 * math.sin(phase_org)
                            + 0.18 * math.sin(2.0 * phase_org)
                            + 0.08 * math.sin(3.0 * phase_org)
                            + rng.uniform(-0.006, 0.006)
                        )
            dsamp.append(val)
        diar_path = os.path.join(self.root, "dialogue_2spk.wav")
        save_wav(diar_path, dsamp, sr)
        drep = diarize_audio(diar_path, num_speakers=2)
        self.assertEqual(drep.num_speakers, 2)
        self.assertGreaterEqual(len(drep.turns), 4)
        statuses = {sp.forensic_status for sp in drep.speakers}
        self.assertIn("SUSPICIOUS", statuses)
        self.assertIn("ORGANIC", statuses)
        self.assertIn("Speaker Diarization", drep.to_markdown())

        # 2. Audio RAG timestamped chunk search
        voice_part = _make_clean_voice(duration=3.0).samples
        noise_part = _make_broadband_noise(duration=2.0).samples
        long_path = os.path.join(self.root, "long_podcast.wav")
        save_wav(long_path, voice_part + noise_part, sr)
        rag_idx = AudioVectorIndex()
        n_chunks = rag_idx.add_chunked(long_path, chunk_sec=2.0, hop_sec=1.0)
        self.assertGreaterEqual(n_chunks, 3)
        rag_hits = rag_idx.search(self.noise_path, top_k=1)
        self.assertGreaterEqual(rag_hits[0]["start_s"], 2.5)
        self.assertIn("timestamp_label", rag_hits[0])

        # 3. Tamper-Evident DSSS Audio Watermarking (sign -> verify -> tamper -> detect!)
        signed_path = os.path.join(self.root, "signed_clean.wav")
        receipt = sign_audio(self.clean_path, signed_path, secret="vault-key-2026", issuer="abitnav")
        self.assertGreater(receipt.snr_db, 20.0)

        v_ok = verify_audio(signed_path, secret="vault-key-2026", issuer="abitnav")
        self.assertTrue(v_ok.watermark_detected)
        self.assertTrue(v_ok.signature_valid)
        self.assertFalse(v_ok.tampered_after_signing)

        v_wrong = verify_audio(signed_path, secret="wrong-secret", issuer="abitnav")
        self.assertFalse(v_wrong.signature_valid)

        # Tamper with signed audio (zero out middle 0.7s while keeping length & outer watermark intact!)
        sbuf = load_audio(signed_path)
        tampered_samples = list(sbuf.samples)
        for i in range(int(sr * 1.1), int(sr * 1.8)):
            tampered_samples[i] = 0.0
        tampered_signed = os.path.join(self.root, "signed_tampered.wav")
        save_wav(tampered_signed, tampered_samples, sr)
        v_tamp = verify_audio(tampered_signed, secret="vault-key-2026", issuer="abitnav")
        self.assertFalse(v_tamp.signature_valid)
        self.assertTrue(v_tamp.tampered_after_signing or not v_tamp.digest_matched)

        # 4. Batch Forensic Folder Triage + HTML/Markdown Dashboard + CLI
        triage_dir = os.path.join(self.root, "evidence_dir")
        os.makedirs(triage_dir, exist_ok=True)
        for src_p, dst_n in (
            (self.clean_path, "01_clean.wav"),
            (self.clean_copy_path, "02_clean_dup.wav"),
            (self.tampered_path, "03_tampered.wav"),
        ):
            save_wav(os.path.join(triage_dir, dst_n), load_audio(src_p))

        html_out = os.path.join(self.root, "triage.html")
        md_out = os.path.join(self.root, "triage.md")
        brep = audit_directory(triage_dir, output_html=html_out, output_markdown=md_out)
        self.assertEqual(brep.total_files, 3)
        self.assertEqual(brep.items[0].relative_path, "03_tampered.wav")
        self.assertGreaterEqual(len(brep.duplicate_pairs), 1)
        self.assertTrue(os.path.exists(html_out))
        with open(html_out, encoding="utf-8") as fh_h:
            self.assertIn("Batch Forensic Triage Dashboard", fh_h.read())
        self.assertTrue(os.path.exists(md_out))

        # Smoke-test new CLI subcommands
        for cmd in (
            ["diarize", diar_path, "--num-speakers", "2", "--agent"],
            ["verify", signed_path, "--secret", "vault-key-2026", "--issuer", "abitnav", "--agent"],
            ["audit-dir", triage_dir, "--agent"],
        ):
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = cli_main(cmd)
            self.assertEqual(rc, 0)
            json.loads(out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
