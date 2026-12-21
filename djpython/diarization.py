# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Zero-Dependency Offline Speaker Diarization & Per-Speaker Forensics for DjPython.

Segments active speech turns via energy VAD, extracts compact timbre + pitch
speaker embeddings per segment, clusters turns via agglomerative cosine
clustering, and runs per-speaker forensic screening (flagging if one speaker
exhibits synthetic zero-jitter or digital zero-padding artifacts while others
are organic).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from djpython.dsp import (
    AudioBuffer,
    PathLike,
    compute_mel_and_mfcc,
    estimate_pitch_f0,
    load_audio,
    stft_magnitudes,
    voice_activity_segments,
)
from djpython.embeddings import cosine_similarity


@dataclass
class SpeakerTurn:
    """A single timestamped speaker turn."""

    speaker: str
    start_s: float
    end_s: float
    duration_s: float
    pitch_hz: float
    rms_db: float
    forensic_note: str = "organic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SpeakerProfile:
    """Aggregated talk-time, acoustic & forensic summary for one speaker."""

    speaker: str
    turn_count: int
    total_talk_s: float
    talk_share_pct: float
    mean_pitch_hz: float
    mean_jitter: float
    digital_zero_runs: int
    forensic_status: str  # ORGANIC | SUSPICIOUS

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiarizationReport:
    """Full offline speaker diarization timeline and per-speaker forensic audit."""

    path: str
    sample_rate: int
    duration_seconds: float
    num_speakers: int
    turns: List[SpeakerTurn] = field(default_factory=list)
    speakers: List[SpeakerProfile] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "sample_rate": self.sample_rate,
            "duration_seconds": self.duration_seconds,
            "num_speakers": self.num_speakers,
            "turns": [t.to_dict() for t in self.turns],
            "speakers": [s.to_dict() for s in self.speakers],
            "summary": self.summary,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# DjPython Speaker Diarization & Per-Speaker Forensics — `{self.path}`",
            "",
            f"- **Detected Speakers:** `{self.num_speakers}` · **Duration:** `{self.duration_seconds:.2f}s` @ `{self.sample_rate} Hz`",
            f"- **Summary:** {self.summary}",
            "",
            "## Speaker Profiles",
            "| Speaker | Turns | Talk Time | Share | Mean F0 | Pitch Jitter | Zero-Runs | Forensic Status |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for sp in self.speakers:
            lines.append(
                f"| **{sp.speaker}** | {sp.turn_count} | {sp.total_talk_s:.2f}s | "
                f"{sp.talk_share_pct:.1f}% | {sp.mean_pitch_hz:.1f} Hz | "
                f"{sp.mean_jitter*100:.2f}% | {sp.digital_zero_runs} | `{sp.forensic_status}` |"
            )
        lines.extend(["", "## Timeline"])
        for t in self.turns:
            lines.append(
                f"- `[{t.start_s:05.2f}s – {t.end_s:05.2f}s]` **{t.speaker}** "
                f"({t.duration_s:.2f}s · F0 `{t.pitch_hz:.0f} Hz` · `{t.rms_db:.1f} dBFS` · `{t.forensic_note}`)"
            )
        return "\n".join(lines)


def _l2_norm(vec: Sequence[float]) -> List[float]:
    n = math.sqrt(sum(v * v for v in vec))
    return [v / n for v in vec] if n > 1e-12 else [0.0 for _ in vec]


def _extract_segment_signature(
    seg: Sequence[float],
    sr: int,
) -> Tuple[List[float], float, float, float, int]:
    """Compute compact speaker timbre+pitch embedding and micro-forensics for one segment."""
    frames, _ = stft_magnitudes(seg, n_fft=512, hop_length=256, max_frames=80)
    mel_frames, mfcc_frames = compute_mel_and_mfcc(frames, sr, n_fft=512, n_mels=24, n_mfcc=13)
    mfcc_mean = [
        sum(f[k] for f in mfcc_frames) / max(1, len(mfcc_frames))
        for k in range(len(mfcc_frames[0]))
    ]
    # 4 broad spectral band ratios
    mel_mean = [
        sum(f[k] for f in mel_frames) / max(1, len(mel_frames))
        for k in range(len(mel_frames[0]))
    ]
    bands = [
        sum(mel_mean[0:6]) / 6.0,
        sum(mel_mean[6:12]) / 6.0,
        sum(mel_mean[12:18]) / 6.0,
        sum(mel_mean[18:24]) / 6.0,
    ]

    bin_hz = sr / 512.0
    cents = []
    for mag in frames:
        ms = sum(mag) + 1e-12
        cents.append(sum((k * bin_hz) * mag[k] for k in range(len(mag))) / ms)
    mean_cent = sum(cents) / max(1, len(cents))

    f0, jitter = estimate_pitch_f0(seg, sr)
    rms = math.sqrt(sum(v * v for v in seg) / max(1, len(seg)))
    rms_db = 20.0 * math.log10(rms + 1e-9)

    # Count digital exact-zero runs inside this speaker turn
    z_runs = 0
    cur_z = 0
    for v in seg:
        if v == 0.0:
            cur_z += 1
            if cur_z == 48:
                z_runs += 1
        else:
            cur_z = 0

    pitch_feat = math.log2(max(60.0, f0) / 100.0) * 2.2 if f0 > 50.0 else 0.0
    vec = [m / 18.0 for m in mfcc_mean] + [b / 6.0 for b in bands] + [
        pitch_feat,
        mean_cent / 2000.0,
    ]
    return _l2_norm(vec), f0, jitter, rms_db, z_runs


def _agglomerative_cluster(
    vectors: List[List[float]],
    max_speakers: int = 4,
    num_speakers: Optional[int] = None,
    sim_threshold: float = 0.85,
) -> List[int]:
    """Deterministic average-linkage cosine agglomerative clustering."""
    n = len(vectors)
    if n == 0:
        return []
    if n == 1:
        return [0]

    clusters: List[List[int]] = [[i] for i in range(n)]

    def _centroid(idxs: List[int]) -> List[float]:
        dim = len(vectors[0])
        c = [sum(vectors[i][d] for i in idxs) / len(idxs) for d in range(dim)]
        return _l2_norm(c)

    target_k = max(1, num_speakers) if num_speakers is not None else 1

    while len(clusters) > target_k:
        centroids = [_centroid(c) for c in clusters]
        best_sim = -2.0
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sim = cosine_similarity(centroids[i], centroids[j])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)

        # If num_speakers wasn't forced, stop when remaining clusters are clearly distinct
        if num_speakers is None and len(clusters) <= max_speakers and best_sim < sim_threshold:
            break

        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    # Order clusters chronologically by first turn index
    clusters.sort(key=lambda c: min(c))
    labels = [0] * n
    for cid, members in enumerate(clusters):
        for idx in members:
            labels[idx] = cid
    return labels


def diarize_buffer(
    buf: AudioBuffer,
    max_speakers: int = 4,
    num_speakers: Optional[int] = None,
    sim_threshold: float = 0.85,
    threshold_db: float = -34.0,
) -> DiarizationReport:
    """Run offline speaker diarization and per-speaker forensic screening."""
    x = buf.samples
    sr = buf.sample_rate
    if not x or sr <= 0:
        raise ValueError("Cannot diarize an empty audio buffer.")

    raw_segs = voice_activity_segments(x, sr, frame_ms=30.0, threshold_db=threshold_db)
    if not raw_segs:
        return DiarizationReport(
            path=buf.path,
            sample_rate=sr,
            duration_seconds=round(buf.duration, 4),
            num_speakers=0,
            summary="No active speech or voiced turns detected above VAD threshold.",
        )

    # Merge only ultra-brief micro-pauses (<= 0.08s) before speaker clustering
    # so crisp speaker handoffs (0.12s-0.25s) remain separate; same-speaker turns merge after clustering.
    merged: List[Tuple[float, float]] = []
    for s in raw_segs:
        st, en = s["start_s"], s["end_s"]
        if merged and (st - merged[-1][1]) <= 0.08:
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))

    windows: List[Tuple[float, float]] = []
    for st, en in merged:
        dur = en - st
        if dur < 0.22:
            continue
        if dur <= 2.2:
            windows.append((st, en))
        else:
            cur = st
            while cur < en - 0.20:
                nxt = min(en, cur + 1.5)
                if (en - nxt) < 0.35:
                    nxt = en
                windows.append((cur, nxt))
                cur = nxt

    if not windows:
        windows = [(raw_segs[0]["start_s"], raw_segs[-1]["end_s"])]

    vecs: List[List[float]] = []
    meta: List[Tuple[float, float, float, float, float, int]] = []
    for st, en in windows:
        i0 = max(0, int(st * sr))
        i1 = min(len(x), int(en * sr))
        if i1 - i0 < 256:
            continue
        vec, f0, jit, rms_db, zruns = _extract_segment_signature(x[i0:i1], sr)
        vecs.append(vec)
        meta.append((st, en, f0, jit, rms_db, zruns))

    labels = _agglomerative_cluster(
        vecs,
        max_speakers=max_speakers,
        num_speakers=num_speakers,
        sim_threshold=sim_threshold,
    )

    # Build raw turns and merge adjacent turns belonging to the same speaker
    turns: List[SpeakerTurn] = []
    per_spk: Dict[str, List[Tuple[float, float, float, int]]] = {}

    for lbl, (st, en, f0, jit, rms_db, zruns) in zip(labels, meta):
        spk = f"Speaker {lbl + 1}"
        dur = round(en - st, 3)
        note = "organic"
        if zruns > 0:
            note = "synthetic_zero_padding"
        elif f0 > 75.0 and jit < 0.0018:
            note = "robotic_low_jitter"

        per_spk.setdefault(spk, []).append((dur, f0, jit, zruns))
        if turns and turns[-1].speaker == spk and (st - turns[-1].end_s) <= 0.40:
            prev = turns[-1]
            new_dur = round(en - prev.start_s, 3)
            turns[-1] = SpeakerTurn(
                speaker=spk,
                start_s=prev.start_s,
                end_s=round(en, 3),
                duration_s=new_dur,
                pitch_hz=round(0.5 * (prev.pitch_hz + f0), 1),
                rms_db=round(0.5 * (prev.rms_db + rms_db), 2),
                forensic_note=note if note != "organic" else prev.forensic_note,
            )
        else:
            turns.append(
                SpeakerTurn(
                    speaker=spk,
                    start_s=round(st, 3),
                    end_s=round(en, 3),
                    duration_s=dur,
                    pitch_hz=round(f0, 1),
                    rms_db=round(rms_db, 2),
                    forensic_note=note,
                )
            )

    total_talk = sum(t.duration_s for t in turns) or 1e-6
    profiles: List[SpeakerProfile] = []
    suspicious_spks: List[str] = []

    for spk in sorted(per_spk.keys()):
        items = per_spk[spk]
        spk_turns = [t for t in turns if t.speaker == spk]
        talk_s = sum(t.duration_s for t in spk_turns)
        pitches = [it[1] for it in items if it[1] > 50.0]
        jits = [it[2] for it in items if it[1] > 50.0]
        mean_f0 = sum(pitches) / len(pitches) if pitches else 0.0
        mean_jit = sum(jits) / len(jits) if jits else 0.0
        z_total = sum(it[3] for it in items)
        is_susp = z_total > 0 or (mean_f0 > 75.0 and mean_jit < 0.0018)
        status = "SUSPICIOUS" if is_susp else "ORGANIC"
        if is_susp:
            suspicious_spks.append(spk)
        profiles.append(
            SpeakerProfile(
                speaker=spk,
                turn_count=len(spk_turns),
                total_talk_s=round(talk_s, 3),
                talk_share_pct=round((talk_s / total_talk) * 100.0, 1),
                mean_pitch_hz=round(mean_f0, 1),
                mean_jitter=round(mean_jit, 5),
                digital_zero_runs=z_total,
                forensic_status=status,
            )
        )

    summary = f"Identified {len(profiles)} speaker(s) across {len(turns)} turn(s) ({total_talk:.2f}s active speech)."
    if suspicious_spks:
        summary += f" Forensic alert: {', '.join(suspicious_spks)} showed synthetic/robotic anomalies."
    else:
        summary += " All detected speakers show organic prosody and thermal noise profiles."

    return DiarizationReport(
        path=buf.path,
        sample_rate=sr,
        duration_seconds=round(buf.duration, 4),
        num_speakers=len(profiles),
        turns=turns,
        speakers=profiles,
        summary=summary,
    )


def diarize_audio(
    path: PathLike,
    max_speakers: int = 4,
    num_speakers: Optional[int] = None,
    sim_threshold: float = 0.85,
) -> DiarizationReport:
    """Load any supported audio file and run offline speaker diarization + forensic screening."""
    return diarize_buffer(
        load_audio(path),
        max_speakers=max_speakers,
        num_speakers=num_speakers,
        sim_threshold=sim_threshold,
    )
