import asyncio
from typing import Awaitable, Callable
from urllib.parse import urlparse

import httpx

from models.config import settings


GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
    except (ValueError, AttributeError):
        pass
    return response.text.strip() or response.reason_phrase


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 30.0)
            except ValueError:
                pass
    return float(2**attempt)


def _normalize_transcription(result: dict) -> dict:
    full_text = str(result.get("text", "")).strip()
    segments = []

    for segment in result.get("segments") or []:
        text = str(segment.get("text", "")).strip()
        if text:
            segments.append(
                {
                    "start": float(segment.get("start", 0.0)),
                    "end": float(segment.get("end", 0.0)),
                    "text": text,
                }
            )

    if not segments and full_text:
        segments = [{"start": 0.0, "end": 0.0, "text": full_text}]

    return {
        "segments": segments,
        "full_text": full_text,
        "language": "en",
    }


async def transcribe_audio(
    audio_url: str,
    client: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict:
    """Transcribe a publicly accessible audio URL using Groq Whisper."""
    if not settings.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")

    parsed_url = urlparse(audio_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("audio_url must be a valid public HTTP or HTTPS URL")

    headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY}"}
    multipart_fields = {
        "url": (None, audio_url),
        "model": (None, settings.GROQ_WHISPER_MODEL),
        "language": (None, "en"),
        "response_format": (None, "verbose_json"),
        "temperature": (None, "0"),
        "timestamp_granularities[]": (None, "segment"),
    }

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=20.0))

    try:
        for attempt in range(MAX_RETRIES):
            response = None
            try:
                response = await client.post(
                    GROQ_TRANSCRIPTION_URL,
                    headers=headers,
                    files=multipart_fields,
                )

                if response.status_code in RETRYABLE_STATUS_CODES:
                    if attempt < MAX_RETRIES - 1:
                        await sleep(_retry_delay(response, attempt))
                        continue

                if response.status_code == 401:
                    raise RuntimeError("Groq authentication failed; check GROQ_API_KEY")

                if response.is_error:
                    message = _error_message(response)
                    raise RuntimeError(
                        f"Groq transcription failed ({response.status_code}): {message}"
                    )

                return _normalize_transcription(response.json())
            except httpx.RequestError as exc:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        "Could not connect to the Groq transcription service"
                    ) from exc
                await sleep(_retry_delay(response, attempt))

        raise RuntimeError("Groq transcription failed after all retry attempts")
    finally:
        if owns_client:
            await client.aclose()
