"""Gemini text-to-speech backend.

Uses the same ``GEMINI_API_KEY`` as Gemini cloud inference, so a server that
already talks to Gemini gets voice output without a second provider account.
"""

from __future__ import annotations

import base64
import io
import os
import re
import wave
from typing import Any, List

import httpx

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_DEFAULT_VOICE_ID = "Charon"
_DEFAULT_SAMPLE_RATE = 24000

# Tried in order: each model has its own quota and availability.
_MODELS = (
    "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
)
_TRY_NEXT_MODEL = {404, 429, 500, 502, 503, 504}

_DEFAULT_STYLE = (
    "Read the text below aloud in its own language, as a refined and composed "
    "personal assistant: deep, calm, precise, courteous, with a hint of dry wit "
    "and an unhurried but fluent pace. Read only the text itself"
)

_VOICES = [
    "Achernar",
    "Achird",
    "Algenib",
    "Algieba",
    "Alnilam",
    "Aoede",
    "Autonoe",
    "Callirrhoe",
    "Charon",
    "Despina",
    "Enceladus",
    "Erinome",
    "Fenrir",
    "Gacrux",
    "Iapetus",
    "Kore",
    "Laomedeia",
    "Leda",
    "Orus",
    "Puck",
    "Pulcherrima",
    "Rasalgethi",
    "Sadachbia",
    "Sadaltager",
    "Schedar",
    "Sulafat",
    "Umbriel",
    "Vindemiatrix",
    "Zephyr",
    "Zubenelgenubi",
]


def _read_audio(payload: Any) -> tuple[bytes, int]:
    """Return ``(pcm, sample_rate)`` from a generateContent response."""
    pcm = b""
    rate = _DEFAULT_SAMPLE_RATE
    for candidate in payload.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            inline = part.get("inlineData") or {}
            if not inline.get("data"):
                continue
            pcm += base64.b64decode(inline["data"])
            match = re.search(r"rate=(\d+)", inline.get("mimeType", ""))
            if match:
                rate = int(match.group(1))
        if pcm:
            break
    return pcm, rate


def _pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap raw 16-bit mono PCM in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


@TTSRegistry.register("gemini_tts")
class GeminiTTSBackend(TTSBackend):
    """Gemini TTS backend — cloud synthesis with a promptable delivery style."""

    backend_id = "gemini_tts"

    def __init__(self, *, api_key: str = "", model: str = "") -> None:
        self._api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
        ).strip()
        model = model or os.environ.get("GEMINI_TTS_MODEL", "")
        self._models = (model,) if model else _MODELS
        self._voice_id = os.environ.get("GEMINI_TTS_VOICE", "") or _DEFAULT_VOICE_ID
        self._style = os.environ.get("GEMINI_TTS_STYLE", "") or _DEFAULT_STYLE

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        """Synthesize *text*. Gemini has no speed field, so *speed* is prompted."""
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY not set")

        # Voice IDs from other backends would be rejected by the API.
        voice = voice_id if voice_id in _VOICES else self._voice_id
        style = self._style
        if speed != 1.0:
            style += f", at about {speed:g} times normal speaking speed"
        body = {
            "contents": [{"parts": [{"text": f"{style}:\n\n{text}"}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
                },
            },
        }

        error = "no audio returned"
        for model in self._models:
            try:
                resp = httpx.post(
                    f"{_API_BASE}/{model}:generateContent",
                    headers={"x-goog-api-key": self._api_key},
                    json=body,
                    timeout=120.0,
                )
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"Gemini TTS request failed ({type(exc).__name__})"
                ) from None
            if resp.status_code != 200:
                error = f"HTTP {resp.status_code}"
                if resp.status_code in _TRY_NEXT_MODEL:
                    continue
                break
            pcm, rate = _read_audio(resp.json())
            if not pcm:
                error = "no audio returned"
                continue
            raw = output_format == "pcm"
            return TTSResult(
                audio=pcm if raw else _pcm_to_wav(pcm, rate),
                format="pcm" if raw else "wav",
                duration_seconds=len(pcm) / (2 * rate),
                voice_id=voice,
                sample_rate=rate,
                metadata={"backend": self.backend_id, "model": model},
            )
        raise RuntimeError(f"Gemini TTS request failed ({error})")

    def available_voices(self) -> List[str]:
        return list(_VOICES)

    def health(self) -> bool:
        return bool(self._api_key)
