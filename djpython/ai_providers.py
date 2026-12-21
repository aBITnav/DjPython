# Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
# Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
# SPDX-License-Identifier: LicenseRef-EASL-1.0
# https://eabhisoft.github.io/eAbhiSoft/license.html

"""AI-First Multimodal Audio Understanding Providers (Gemini API + Offline Engine).

Combines DjPython's deterministic acoustic insights & forensic audit with
optional native multimodal LLM understanding via the Google Gemini API
(REST stdlib client — zero extra SDK required when GEMINI_API_KEY is set!).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from djpython.dsp import PathLike
from djpython.forensics import audit_audio
from djpython.insights import analyze_audio


DEFAULT_PROMPT = (
    "Analyze this audio clip thoroughly. Return a concise JSON object with keys: "
    "'summary' (2 sentences), 'transcript' (verbatim speech if present, else null), "
    "'speakers' (estimated speaker count and tone/emotion), "
    "'acoustic_events' (list of notable sounds/music/background cues), "
    "'forensic_observations' (any audible cuts, background changes, clipping, or synthetic artifacts), "
    "and 'action_items' (list of key takeaways or tasks mentioned)."
)


def _call_gemini_audio(
    path: Path,
    prompt: str,
    api_key: str,
    model: str = "gemini-2.5-flash",
    timeout_s: int = 45,
) -> Dict[str, Any]:
    """Call Google Gemini generateContent REST API with inline base64 audio."""
    raw_bytes = path.read_bytes()
    b64_data = base64.b64encode(raw_bytes).decode("ascii")
    ext = path.suffix.lower()
    mime = {
        ".wav": "audio/wav",
        ".mp3": "audio/mp3",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".aiff": "audio/aiff",
        ".aif": "audio/aiff",
        ".webm": "audio/webm",
        ".mp4": "audio/mp4",
    }.get(ext, "audio/wav")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": b64_data}},
                ]
            }
        ],
        "generationConfig": {"response_mime_type": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    text = (
        body.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {"raw_response": text}
    return {"provider": "gemini", "model": model, "llm_analysis": parsed}


def understand_audio(
    path: PathLike,
    prompt: Optional[str] = None,
    provider: str = "auto",
    model: str = "gemini-2.5-flash",
    include_forensics: bool = True,
) -> Dict[str, Any]:
    """Run AI-first audio understanding: Acoustic Insights + Forensics + optional Gemini LLM.

    - ``provider="auto"`` uses Gemini if ``GEMINI_API_KEY`` is set, otherwise runs
      the deterministic local acoustic + forensic intelligence engine cleanly offline.
    - ``provider="local"`` forces 100% offline deterministic analysis.
    - ``provider="gemini"`` requires ``GEMINI_API_KEY`` in the environment.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    insights = analyze_audio(p)
    forensics = audit_audio(p) if include_forensics else None

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    use_gemini = provider == "gemini" or (provider == "auto" and bool(api_key))

    ai_block: Dict[str, Any]
    if use_gemini:
        if not api_key:
            raise ValueError("provider='gemini' requires GEMINI_API_KEY environment variable.")
        try:
            ai_block = _call_gemini_audio(p, prompt or DEFAULT_PROMPT, api_key=api_key, model=model)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            ai_block = {
                "provider": "local_fallback",
                "warning": f"Gemini API request failed ({exc}); returned local acoustic & forensic insights.",
            }
    else:
        ai_block = {
            "provider": "local_acoustic",
            "note": (
                "Offline deterministic acoustic & forensic engine active. "
                "Set GEMINI_API_KEY to enable multimodal transcript, speaker & semantic LLM analysis."
            ),
            "executive_summary": " ".join(insights.key_insights[:3]),
        }

    result: Dict[str, Any] = {
        "file": str(p),
        "ai_understanding": ai_block,
        "acoustic_insights": insights.to_dict(),
    }
    if forensics is not None:
        result["forensics"] = forensics.to_dict()
    return result
