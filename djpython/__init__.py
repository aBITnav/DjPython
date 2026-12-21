# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""DjPython v2.2: AI-First Multi-Format Audio Intelligence, Diarization, RAG, Watermarking & 8-Pillar Forensics."""

from djpython.ai_providers import understand_audio
from djpython.batch import BatchAuditReport, BatchItemResult, audit_directory
from djpython.diarization import (
    DiarizationReport,
    SpeakerProfile,
    SpeakerTurn,
    diarize_audio,
    diarize_buffer,
)
from djpython.dsp import (
    SUPPORTED_AUDIO_EXTENSIONS,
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
    AudioEmbedding,
    AudioVectorIndex,
    compare_audio,
    cosine_similarity,
    embed_audio,
    embed_buffer,
    fingerprint_audio,
    fingerprint_buffer,
    fingerprint_similarity,
)
from djpython.forensics import (
    ForensicFinding,
    ForensicReport,
    audit_audio,
    audit_buffer,
    extract_audio_metadata,
)
from djpython.insights import AudioInsights, analyze_audio, analyze_buffer
from djpython.watermark import (
    VerificationReport,
    WatermarkReceipt,
    sign_audio,
    sign_buffer,
    verify_audio,
    verify_buffer,
)

try:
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
except ImportError:  # pragma: no cover - optional numpy/scipy acceleration
    AudioInfo = None  # type: ignore[assignment]
    align_channels = None  # type: ignore[assignment]
    apply_fade = None  # type: ignore[assignment]
    fade = None  # type: ignore[assignment]
    gain = None  # type: ignore[assignment]
    get_info = None  # type: ignore[assignment]
    loud = None  # type: ignore[assignment]
    mix = None  # type: ignore[assignment]
    mix_tracks = None  # type: ignore[assignment]
    normalize_audio = None  # type: ignore[assignment]
    read_wav = None  # type: ignore[assignment]
    resample_audio = None  # type: ignore[assignment]
    write_wav = None  # type: ignore[assignment]

__version__ = "2.2.0"

__all__ = [
    "AudioBuffer",
    "AudioEmbedding",
    "AudioInfo",
    "AudioInsights",
    "AudioVectorIndex",
    "BatchAuditReport",
    "BatchItemResult",
    "DiarizationReport",
    "ForensicFinding",
    "ForensicReport",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "SpeakerProfile",
    "SpeakerTurn",
    "VerificationReport",
    "WatermarkReceipt",
    "__version__",
    "align_channels",
    "analyze_audio",
    "analyze_buffer",
    "apply_fade",
    "audit_audio",
    "audit_buffer",
    "audit_directory",
    "available_decoders",
    "compare_audio",
    "cosine_similarity",
    "diarize_audio",
    "diarize_buffer",
    "embed_audio",
    "embed_buffer",
    "extract_audio_metadata",
    "fade",
    "fingerprint_audio",
    "fingerprint_buffer",
    "fingerprint_similarity",
    "gain",
    "get_info",
    "highpass_filter",
    "load_audio",
    "load_wav",
    "loud",
    "lowpass_filter",
    "mix",
    "mix_tracks",
    "normalize_audio",
    "normalize_lufs_approx",
    "read_wav",
    "resample_audio",
    "save_audio",
    "save_wav",
    "sign_audio",
    "sign_buffer",
    "trim_silence",
    "understand_audio",
    "verify_audio",
    "verify_buffer",
    "voice_activity_segments",
    "write_wav",
]
