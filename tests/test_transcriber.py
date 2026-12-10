import json

import httpx
import pytest

from models.config import settings
from services.transcriber import GROQ_TRANSCRIPTION_URL, transcribe_audio


@pytest.mark.asyncio
async def test_transcribe_audio_uses_groq_url_and_normalizes_segments(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

    async def handler(request: httpx.Request) -> httpx.Response:
        body = (await request.aread()).decode()
        assert str(request.url) == GROQ_TRANSCRIPTION_URL
        assert request.headers["authorization"] == "Bearer test-key"
        assert "https://cdn.example.com/audio.wav" in body
        assert "whisper-large-v3-turbo" in body
        assert "verbose_json" in body
        assert "timestamp_granularities[]" in body
        return httpx.Response(
            200,
            json={
                "text": "Hello world.",
                "segments": [
                    {"start": 0, "end": 1.25, "text": " Hello"},
                    {"start": 1.25, "end": 2.5, "text": " world. "},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await transcribe_audio(
            "https://cdn.example.com/audio.wav",
            client=client,
        )

    assert result == {
        "full_text": "Hello world.",
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 1.25, "text": "Hello"},
            {"start": 1.25, "end": 2.5, "text": "world."},
        ],
    }


@pytest.mark.asyncio
async def test_transcribe_audio_retries_rate_limits(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    attempts = 0
    delays = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "0.25"},
                json={"error": {"message": "Rate limit reached"}},
            )
        return httpx.Response(200, json={"text": "Done", "segments": []})

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await transcribe_audio(
            "https://cdn.example.com/audio.wav",
            client=client,
            sleep=fake_sleep,
        )

    assert attempts == 2
    assert delays == [0.25]
    assert result["segments"] == [{"start": 0.0, "end": 0.0, "text": "Done"}]


@pytest.mark.asyncio
async def test_transcribe_audio_reports_invalid_api_key(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "invalid-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            content=json.dumps({"error": {"message": "Invalid API Key"}}),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="Groq authentication failed"):
            await transcribe_audio(
                "https://cdn.example.com/audio.wav",
                client=client,
            )


@pytest.mark.asyncio
async def test_transcribe_audio_requires_configuration(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")

    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not configured"):
        await transcribe_audio("https://cdn.example.com/audio.wav")
