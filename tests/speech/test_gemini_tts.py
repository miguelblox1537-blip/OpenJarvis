"""Tests for the Gemini text-to-speech backend."""

from __future__ import annotations

import base64
import io
import json
import wave

import httpx
import pytest

from openjarvis.speech import _tts_discovery
from openjarvis.speech.gemini_tts import _API_BASE, _MODELS, GeminiTTSBackend

_PCM = b"\x01\x00" * 2400


def _url(model: str) -> str:
    return f"{_API_BASE}/{model}:generateContent"


def _audio() -> httpx.Response:
    data = base64.b64encode(_PCM).decode()
    part = {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": data}}
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [part]}}]})


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_TTS_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GEMINI_TTS_VOICE", raising=False)
    monkeypatch.delenv("GEMINI_TTS_STYLE", raising=False)


def test_returns_playable_wav(respx_mock) -> None:
    route = respx_mock.post(_url(_MODELS[0])).mock(return_value=_audio())

    result = GeminiTTSBackend(api_key="k").synthesize("Olá", voice_id="Orus")

    with wave.open(io.BytesIO(result.audio)) as wav:
        assert wav.getframerate() == 24000
        assert wav.readframes(wav.getnframes()) == _PCM
    request = route.calls.last.request
    body = json.loads(request.content)
    voice = body["generationConfig"]["speechConfig"]["voiceConfig"]
    assert voice["prebuiltVoiceConfig"]["voiceName"] == "Orus"
    assert body["contents"][0]["parts"][0]["text"].endswith("\n\nOlá")
    assert request.headers["x-goog-api-key"] == "k"
    assert "key=" not in str(request.url)


def test_other_backends_voice_is_replaced(respx_mock) -> None:
    respx_mock.post(_url(_MODELS[0])).mock(return_value=_audio())

    result = GeminiTTSBackend(api_key="k").synthesize("oi", voice_id="bm_george")

    assert result.voice_id == "Charon"


@pytest.mark.parametrize("status", [404, 429, 500])
def test_unavailable_model_falls_through_to_the_next(respx_mock, status) -> None:
    respx_mock.post(_url(_MODELS[0])).mock(return_value=httpx.Response(status))
    respx_mock.post(_url(_MODELS[1])).mock(return_value=_audio())

    result = GeminiTTSBackend(api_key="k").synthesize("oi")

    assert result.metadata["model"] == _MODELS[1]


def test_rejected_key_stops_at_once_without_leaking_it(respx_mock) -> None:
    route = respx_mock.post(_url(_MODELS[0])).mock(return_value=httpx.Response(400))

    with pytest.raises(RuntimeError, match="HTTP 400") as exc:
        GeminiTTSBackend(api_key="secret-key").synthesize("oi")

    assert route.call_count == 1
    assert "secret-key" not in str(exc.value)


def test_health_requires_a_key(monkeypatch) -> None:
    assert GeminiTTSBackend().health() is False
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert GeminiTTSBackend().health() is True


def test_default_voice_is_one_the_backend_accepts() -> None:
    assert "gemini_tts" in _tts_discovery.TTS_BACKEND_ORDER
    voice = _tts_discovery.default_voice_for("gemini_tts")
    # Empty lets GEMINI_TTS_VOICE, then the built-in default, decide.
    assert voice == "" or voice in GeminiTTSBackend().available_voices()
