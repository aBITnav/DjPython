# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""Batch Forensic Folder Triage, Cross-File Duplicate Detection & Dashboard Export.

Scans an entire directory of mixed-format audio files (WAV, MP3, FLAC, M4A,
OGG, AIFF, CAF, etc.), ranks them by forensic authenticity risk (HIGH -> LOW),
flags cross-file near-duplicates via 128-dim cosine embeddings, and renders
standalone dark-mode HTML and Markdown forensic triage dashboards.
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from djpython.dsp import SUPPORTED_AUDIO_EXTENSIONS, PathLike
from djpython.embeddings import cosine_similarity, embed_audio
from djpython.forensics import audit_audio
from djpython.insights import analyze_audio


@dataclass
class BatchItemResult:
    """Summary of forensic + acoustic analysis for a single file in a batch audit."""

    relative_path: str
    path: str
    source_format: str
    duration_seconds: float
    sample_rate: int
    authenticity_score: int
    risk_level: str
    content_type: str
    loudness_lufs: float
    splice_count: int
    clone_count: int
    finding_titles: List[str] = field(default_factory=list)
    verdict: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchAuditReport:
    """Complete folder-wide forensic triage report."""

    directory: str
    scanned_at_utc: str
    total_files: int
    high_risk_count: int
    moderate_risk_count: int
    low_risk_count: int
    error_count: int
    items: List[BatchItemResult] = field(default_factory=list)
    duplicate_pairs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "directory": self.directory,
            "scanned_at_utc": self.scanned_at_utc,
            "total_files": self.total_files,
            "high_risk_count": self.high_risk_count,
            "moderate_risk_count": self.moderate_risk_count,
            "low_risk_count": self.low_risk_count,
            "error_count": self.error_count,
            "items": [it.to_dict() for it in self.items],
            "duplicate_pairs": self.duplicate_pairs,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# DjPython Batch Forensic Triage Report — `{self.directory}`",
            "",
            f"- **Scanned At:** `{self.scanned_at_utc}`",
            f"- **Files Audited:** `{self.total_files}` (`HIGH`: **{self.high_risk_count}**, `MODERATE`: **{self.moderate_risk_count}**, `LOW`: **{self.low_risk_count}**, `ERRORS`: **{self.error_count}**)",
            f"- **Cross-File Near-Duplicates Found:** `{len(self.duplicate_pairs)}`",
            "",
            "## Ranked Triage Table (Highest Risk First)",
            "| File | Format | Duration | Score | Risk | Splices | Clones | Key Findings |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for it in self.items:
            ft = "; ".join(it.finding_titles[:3]) if it.finding_titles else (it.error or "Clean")
            lines.append(
                f"| `{it.relative_path}` | `{it.source_format.upper()}` | {it.duration_seconds:.2f}s | "
                f"**{it.authenticity_score}/100** | `{it.risk_level}` | {it.splice_count} | {it.clone_count} | {ft} |"
            )
        if self.duplicate_pairs:
            lines.extend(["", "## Cross-File Near-Duplicate Clusters"])
            for dup in self.duplicate_pairs:
                lines.append(
                    f"- `{dup['file_a']}` ↔ `{dup['file_b']}` (**cosine similarity `{dup['similarity']:.4f}`**)"
                )
        return "\n".join(lines)

    def to_html(self) -> str:
        """Render a self-contained dark-mode HTML forensic triage dashboard."""
        rows_html = []
        for it in self.items:
            badge_cls = (
                "coral" if it.risk_level == "HIGH" else "gold" if it.risk_level == "MODERATE" else "green"
            )
            findings_txt = "; ".join(it.finding_titles[:4]) if it.finding_titles else (it.error or "All 8 forensic pillars clean")
            rows_html.append(
                "<tr>"
                f"<td><code>{html.escape(it.relative_path)}</code></td>"
                f"<td><span class='tag'>{html.escape(it.source_format.upper())}</span></td>"
                f"<td>{it.duration_seconds:.2f}s</td>"
                f"<td><strong>{it.authenticity_score}</strong>/100</td>"
                f"<td><span class='pill {badge_cls}'>{html.escape(it.risk_level)}</span></td>"
                f"<td>{it.splice_count}</td>"
                f"<td>{it.clone_count}</td>"
                f"<td class='detail'>{html.escape(findings_txt)}</td>"
                "</tr>"
            )
        dups_html = (
            "".join(
                f"<li><code>{html.escape(d['file_a'])}</code> ↔ <code>{html.escape(d['file_b'])}</code> "
                f"— similarity <strong>{d['similarity']:.4f}</strong></li>"
                for d in self.duplicate_pairs
            )
            if self.duplicate_pairs
            else "<li class='muted'>No cross-file near-duplicates detected above 0.96 cosine similarity.</li>"
        )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DjPython Forensic Triage Dashboard</title>
<style>
  body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif; background:#050810; color:#f1f5f9; padding:24px; }}
  .wrap {{ max-width:1280px; margin:0 auto; }}
  h1 {{ font-size:20px; margin:0 0 6px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:#0b1120; border:1px solid rgba(148,163,184,0.2); border-radius:12px; padding:14px; }}
  .kpi-k {{ font-size:11px; text-transform:uppercase; color:#94a3b8; letter-spacing:0.05em; }}
  .kpi-v {{ font-size:24px; font-weight:700; margin-top:4px; color:#58c4dd; }}
  .kpi-v.coral {{ color:#fc6255; }} .kpi-v.gold {{ color:#f0c419; }} .kpi-v.green {{ color:#83c167; }}
  .card {{ background:#0b1120; border:1px solid rgba(148,163,184,0.2); border-radius:14px; overflow:hidden; margin-bottom:18px; }}
  .card-hd {{ padding:12px 16px; border-bottom:1px solid rgba(148,163,184,0.18); font-size:12px; font-weight:700; text-transform:uppercase; color:#94a3b8; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:10px 14px; border-bottom:1px solid rgba(148,163,184,0.12); }}
  th {{ color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; color:#e2e8f0; }}
  .tag {{ background:#10182b; border:1px solid rgba(148,163,184,0.25); padding:2px 7px; border-radius:6px; font-size:11px; }}
  .pill {{ font-size:11px; font-weight:700; padding:3px 9px; border-radius:999px; }}
  .pill.coral {{ background:rgba(252,98,85,0.15); color:#fc6255; border:1px solid rgba(252,98,85,0.45); }}
  .pill.gold {{ background:rgba(240,196,25,0.15); color:#f0c419; border:1px solid rgba(240,196,25,0.45); }}
  .pill.green {{ background:rgba(131,193,103,0.15); color:#83c167; border:1px solid rgba(131,193,103,0.45); }}
  .detail {{ color:#cbd5e1; font-size:12.5px; }}
  ul {{ margin:0; padding:14px 28px; line-height:1.7; font-size:13px; }}
  .muted {{ color:#94a3b8; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>DjPython v2.2 — Batch Forensic Triage Dashboard</h1>
  <div class="sub">Directory: <code>{html.escape(self.directory)}</code> · Audited: {html.escape(self.scanned_at_utc)}</div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-k">Files Audited</div><div class="kpi-v">{self.total_files}</div></div>
    <div class="kpi"><div class="kpi-k">High Risk</div><div class="kpi-v coral">{self.high_risk_count}</div></div>
    <div class="kpi"><div class="kpi-k">Moderate Risk</div><div class="kpi-v gold">{self.moderate_risk_count}</div></div>
    <div class="kpi"><div class="kpi-k">Low Risk</div><div class="kpi-v green">{self.low_risk_count}</div></div>
    <div class="kpi"><div class="kpi-k">Near-Duplicates</div><div class="kpi-v">{len(self.duplicate_pairs)}</div></div>
  </div>
  <div class="card">
    <div class="card-hd">Ranked Audio Evidence (Highest Risk First)</div>
    <table>
      <thead><tr><th>File</th><th>Format</th><th>Dur</th><th>Score</th><th>Risk</th><th>Splices</th><th>Clones</th><th>Findings</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
  <div class="card">
    <div class="card-hd">Cross-File Near-Duplicate Detection (128-Dim Cosine &ge; 0.96)</div>
    <ul>{dups_html}</ul>
  </div>
</div>
</body>
</html>"""


def audit_directory(
    directory: PathLike,
    recursive: bool = True,
    duplicate_threshold: float = 0.96,
    output_html: Optional[PathLike] = None,
    output_markdown: Optional[PathLike] = None,
    output_json: Optional[PathLike] = None,
) -> BatchAuditReport:
    """Audit all supported audio files in a directory, detect duplicates & optionally write reports."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {root}")

    allowed = set(SUPPORTED_AUDIO_EXTENSIONS)
    iterator = root.rglob("*") if recursive else root.glob("*")
    files = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in allowed)

    items: List[BatchItemResult] = []
    embeddings: List[Tuple[str, List[float]]] = []
    high_c = mod_c = low_c = err_c = 0

    for fp in files:
        rel = str(fp.relative_to(root))
        try:
            rep = audit_audio(fp)
            ins = analyze_audio(fp)
            emb = embed_audio(fp)
            embeddings.append((rel, emb.vector))
            if rep.risk_level == "HIGH":
                high_c += 1
            elif rep.risk_level == "MODERATE":
                mod_c += 1
            else:
                low_c += 1
            items.append(
                BatchItemResult(
                    relative_path=rel,
                    path=str(fp),
                    source_format=rep.source_format,
                    duration_seconds=rep.duration_seconds,
                    sample_rate=rep.sample_rate,
                    authenticity_score=rep.authenticity_score,
                    risk_level=rep.risk_level,
                    content_type=ins.content_type,
                    loudness_lufs=ins.loudness_lufs_approx,
                    splice_count=len(rep.splice_timestamps_s),
                    clone_count=len(rep.copy_move_clones),
                    finding_titles=[f.title for f in rep.findings if f.severity != "info"],
                    verdict=rep.verdict,
                )
            )
        except Exception as exc:
            err_c += 1
            items.append(
                BatchItemResult(
                    relative_path=rel,
                    path=str(fp),
                    source_format=fp.suffix.lower().lstrip(".") or "unknown",
                    duration_seconds=0.0,
                    sample_rate=0,
                    authenticity_score=0,
                    risk_level="ERROR",
                    content_type="Unreadable",
                    loudness_lufs=-99.0,
                    splice_count=0,
                    clone_count=0,
                    error=str(exc),
                )
            )

    # Sort highest risk / lowest score first
    risk_order = {"HIGH": 0, "MODERATE": 1, "ERROR": 2, "LOW": 3}
    items.sort(key=lambda it: (risk_order.get(it.risk_level, 4), it.authenticity_score, it.relative_path))

    # Cross-file near-duplicate detection via 128-dim cosine similarity
    dup_pairs: List[Dict[str, Any]] = []
    for i in range(len(embeddings)):
        name_a, vec_a = embeddings[i]
        for j in range(i + 1, len(embeddings)):
            name_b, vec_b = embeddings[j]
            sim = cosine_similarity(vec_a, vec_b)
            if sim >= duplicate_threshold:
                dup_pairs.append({"file_a": name_a, "file_b": name_b, "similarity": round(sim, 5)})
    dup_pairs.sort(key=lambda d: d["similarity"], reverse=True)

    report = BatchAuditReport(
        directory=str(root),
        scanned_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        total_files=len(files),
        high_risk_count=high_c,
        moderate_risk_count=mod_c,
        low_risk_count=low_c,
        error_count=err_c,
        items=items,
        duplicate_pairs=dup_pairs,
    )

    if output_html:
        p_html = Path(output_html)
        p_html.parent.mkdir(parents=True, exist_ok=True)
        p_html.write_text(report.to_html(), encoding="utf-8")
    if output_markdown:
        p_md = Path(output_markdown)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(report.to_markdown(), encoding="utf-8")
    if output_json:
        p_js = Path(output_json)
        p_js.parent.mkdir(parents=True, exist_ok=True)
        p_js.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report
