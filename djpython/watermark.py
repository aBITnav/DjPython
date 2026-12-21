# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Tamper-Evident Spread-Spectrum Audio Watermarking & Verification for DjPython.

Embeds an imperceptible high-band Direct-Sequence Spread Spectrum (DSSS)
cryptographic watermark carrying:
  - 16-bit sync magic header (0xD7A1)
  - 32-bit HMAC-SHA256 keyed perceptual content & duration digest
  - 16-bit CRC-16/CCITT integrity check

Because the watermark is modulated onto alternating-sign high-frequency chips
and verified after 1st-difference pre-whitening, it remains imperceptible
(~-44 dB below signal, SNR > 30 dB), survives 16-bit PCM quantization and
metadata stripping, and immediately flags post-signing cuts, splices, or
content modifications.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence, Tuple

from djpython.dsp import AudioBuffer, PathLike, load_audio, save_audio

_MAGIC = 0xD7A1
_N_BITS = 64


@dataclass
class WatermarkReceipt:
    """Receipt returned after signing an audio file with a tamper-evident watermark."""

    source: str
    output: str
    issuer: str
    signed_at_utc: str
    content_digest_hex: str
    strength: float
    snr_db: float
    sample_rate: int
    duration_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    """Result of verifying a tamper-evident DjPython audio watermark."""

    path: str
    issuer: str
    watermark_detected: bool
    signature_valid: bool
    tampered_after_signing: bool
    magic_matched: bool
    crc_valid: bool
    digest_matched: bool
    recovered_digest_hex: str
    expected_digest_hex: str
    correlation_confidence: float
    verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _perceptual_digest_32(samples: Sequence[float], sample_rate: int, secret: str, issuer: str) -> int:
    """Compute a coarse 32-bit keyed digest invariant to -44 dB watermark noise, sensitive to edits."""
    n = len(samples)
    if n == 0 or sample_rate <= 0:
        return 0
    # 8 coarse time-segment RMS energy buckets quantized to 3 dB steps + duration quantized to 0.1s
    n_seg = 8
    seg_len = max(1, n // n_seg)
    buckets: List[int] = []
    for s in range(n_seg):
        i0 = s * seg_len
        i1 = n if s == n_seg - 1 else (s + 1) * seg_len
        chunk = samples[i0:i1]
        rms = math.sqrt(sum(v * v for v in chunk) / max(1, len(chunk)))
        db = 20.0 * math.log10(rms + 1e-6)
        buckets.append(int(round(db / 3.0)))
    dur_tenths = int(round((n / float(sample_rate)) * 10.0))
    msg = f"{issuer}|sr={sample_rate}|dur={dur_tenths}|b={','.join(str(b) for b in buckets)}".encode("utf-8")
    key = (secret or "djpython-public-watermark").encode("utf-8")
    mac = hmac.new(key, msg, hashlib.sha256).digest()
    return struct.unpack(">I", mac[:4])[0]


def _pack_payload_bits(digest32: int) -> List[int]:
    body = struct.pack(">HI", _MAGIC, digest32)
    crc = _crc16_ccitt(body)
    full = body + struct.pack(">H", crc)
    bits: List[int] = []
    for byte in full:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    assert len(bits) == _N_BITS
    return bits


def _unpack_payload_bits(bits: Sequence[int]) -> Tuple[int, int, int, bool]:
    raw = bytearray()
    for i in range(0, _N_BITS, 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | (1 if b else 0)
        raw.append(val)
    magic, digest32, crc = struct.unpack(">HIH", bytes(raw))
    expected_crc = _crc16_ccitt(bytes(raw[:6]))
    return magic, digest32, crc, (crc == expected_crc)


def _chip_sequence(length: int, secret: str, issuer: str) -> List[float]:
    """Deterministic zero-mean high-band modulated ±1 PN chip sequence."""
    seed_bytes = hashlib.sha256(f"djpython-dsss|{issuer}|{secret}".encode("utf-8")).digest()
    state = int.from_bytes(seed_bytes[:8], "big") or 0x9E3779B97F4A7C15
    chips: List[float] = []
    for k in range(length):
        # Xorshift64* PRNG (fast & deterministic across all Python versions)
        state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
        state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
        state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
        bit = ((state * 0x2545F4914F6CDD1D) >> 63) & 1
        pn = 1.0 if bit else -1.0
        # Multiply by (-1)^k to place watermark in Nyquist high-band away from speech formants
        chips.append(pn if (k & 1) == 0 else -pn)
    return chips


def sign_buffer(
    buf: AudioBuffer,
    secret: str = "",
    issuer: str = "djpython",
    strength: float = 0.0045,
) -> Tuple[AudioBuffer, str, float]:
    """Embed a tamper-evident DSSS watermark into an AudioBuffer."""
    x = list(buf.samples)
    n = len(x)
    if n < _N_BITS * 32:
        raise ValueError("Audio clip is too short to embed a 64-bit watermark (need >= 2048 samples).")

    digest32 = _perceptual_digest_32(x, buf.sample_rate, secret=secret, issuer=issuer)
    bits = _pack_payload_bits(digest32)

    chips_per_bit = n // _N_BITS
    usable = chips_per_bit * _N_BITS
    chips = _chip_sequence(usable, secret=secret, issuer=issuer)

    out = list(x)
    wm_sq = 0.0
    sig_sq = 0.0
    for b_idx, bit in enumerate(bits):
        sign = 1.0 if bit == 1 else -1.0
        base = b_idx * chips_per_bit
        for k in range(chips_per_bit):
            idx = base + k
            delta = strength * sign * chips[idx]
            sig_sq += x[idx] * x[idx]
            wm_sq += delta * delta
            out[idx] = max(-1.0, min(1.0, x[idx] + delta))

    snr_db = 10.0 * math.log10((sig_sq + 1e-12) / (wm_sq + 1e-12))
    signed_buf = AudioBuffer(
        sample_rate=buf.sample_rate,
        samples=out,
        channels=1,
        path=buf.path,
        source_format=buf.source_format,
        decoder_used=buf.decoder_used,
    )
    return signed_buf, f"{digest32:08x}", round(snr_db, 2)


def sign_audio(
    source: PathLike,
    output: PathLike,
    secret: str = "",
    issuer: str = "djpython",
    strength: float = 0.0045,
) -> WatermarkReceipt:
    """Sign any audio file with an imperceptible tamper-evident watermark and write to output."""
    buf = load_audio(source)
    signed_buf, digest_hex, snr_db = sign_buffer(buf, secret=secret, issuer=issuer, strength=strength)
    out_path = save_audio(output, signed_buf)
    return WatermarkReceipt(
        source=str(source),
        output=out_path,
        issuer=issuer,
        signed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        content_digest_hex=digest_hex,
        strength=strength,
        snr_db=snr_db,
        sample_rate=buf.sample_rate,
        duration_seconds=round(buf.duration, 4),
    )


def verify_buffer(
    buf: AudioBuffer,
    secret: str = "",
    issuer: str = "djpython",
) -> VerificationReport:
    """Detect and verify a DjPython DSSS watermark in an AudioBuffer."""
    x = buf.samples
    n = len(x)
    if n < _N_BITS * 32:
        return VerificationReport(
            path=buf.path,
            issuer=issuer,
            watermark_detected=False,
            signature_valid=False,
            tampered_after_signing=False,
            magic_matched=False,
            crc_valid=False,
            digest_matched=False,
            recovered_digest_hex="",
            expected_digest_hex="",
            correlation_confidence=0.0,
            verdict="Audio clip too short to contain a DjPython watermark.",
        )

    chips_per_bit = n // _N_BITS
    usable = chips_per_bit * _N_BITS
    chips = _chip_sequence(usable, secret=secret, issuer=issuer)

    # 1st-difference pre-whitening filter suppresses voice/music by 20-30 dB and boosts (-1)^k watermark
    diff = [0.0] * usable
    diff[0] = x[0]
    for i in range(1, usable):
        diff[i] = x[i] - x[i - 1]

    recovered_bits: List[int] = []
    bit_zscores: List[float] = []
    for b_idx in range(_N_BITS):
        base = b_idx * chips_per_bit
        corr = 0.0
        sq_sum = 0.0
        for k in range(chips_per_bit):
            v = diff[base + k]
            corr += v * chips[base + k]
            sq_sum += v * v
        rms_d = math.sqrt(sq_sum / max(1, chips_per_bit)) + 1e-12
        # Normalized SNR z-score for this bit
        z = abs(corr) / (rms_d * math.sqrt(chips_per_bit))
        bit_zscores.append(z)
        recovered_bits.append(1 if corr >= 0.0 else 0)

    mean_z = sum(bit_zscores) / len(bit_zscores)
    magic, rec_digest32, _, crc_ok = _unpack_payload_bits(recovered_bits)
    exp_digest32 = _perceptual_digest_32(x, buf.sample_rate, secret=secret, issuer=issuer)

    magic_ok = magic == _MAGIC
    digest_ok = rec_digest32 == exp_digest32
    confidence = round(min(1.0, mean_z / 6.0), 4)

    watermark_detected = (magic_ok and crc_ok) or (magic_ok and mean_z >= 2.2)
    signature_valid = magic_ok and crc_ok and digest_ok
    tampered = watermark_detected and (not digest_ok or not crc_ok)

    if signature_valid:
        verdict = "VERIFIED AUTHENTIC: Valid DjPython watermark detected and perceptual content digest matches."
    elif tampered:
        verdict = "TAMPERING DETECTED: DjPython watermark header was found, but audio content/energy was modified after signing!"
    else:
        verdict = "NO VALID WATERMARK: No matching DjPython watermark found (unsigned file, wrong secret/issuer, or heavily altered length)."

    return VerificationReport(
        path=buf.path,
        issuer=issuer,
        watermark_detected=watermark_detected,
        signature_valid=signature_valid,
        tampered_after_signing=tampered,
        magic_matched=magic_ok,
        crc_valid=crc_ok,
        digest_matched=digest_ok,
        recovered_digest_hex=f"{rec_digest32:08x}",
        expected_digest_hex=f"{exp_digest32:08x}",
        correlation_confidence=confidence,
        verdict=verdict,
    )


def verify_audio(path: PathLike, secret: str = "", issuer: str = "djpython") -> VerificationReport:
    """Load any supported audio file and verify its tamper-evident DjPython watermark."""
    return verify_buffer(load_audio(path), secret=secret, issuer=issuer)
