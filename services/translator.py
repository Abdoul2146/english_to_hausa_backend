import os
import time

import httpx

from models.config import settings

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
# Groq is the primary translation provider (same account already used for Whisper).
GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
# Gemini stays as a fallback for when its project quota is available again.
GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]

SYSTEM_PROMPT = (
    "You are a professional translator. Translate English text to Hausa "
    "(the Chadic language spoken in Nigeria and Niger). Return ONLY the Hausa "
    "translation, with no explanations, notes, or English text."
)

USER_PROMPT = "English: {text}\nHausa:"

MAX_RETRIES = 3
MAX_OUTPUT_TOKENS = 4096
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class TranslationError(RuntimeError):
    """Raised when every configured provider/model fails."""


def _groq_models() -> list[str]:
    override = os.getenv("GROQ_TRANSLATION_MODELS", "").strip()
    if override:
        return [m.strip() for m in override.split(",") if m.strip()]
    return GROQ_MODELS


def _gemini_models() -> list[str]:
    override = os.getenv("GEMINI_MODELS", "").strip()
    if override:
        return [m.strip() for m in override.split(",") if m.strip()]
    return GEMINI_MODELS


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
        error = body.get("error", body)
        if isinstance(error, dict):
            return f"{error.get('status') or error.get('type') or ''}: {error.get('message', '')}".strip(": ")
        return str(error)[:300]
    except ValueError:
        return response.text[:300]


def _translate_with_groq(text: str) -> str:
    if not settings.GROQ_API_KEY:
        raise TranslationError("GROQ_API_KEY is not set")

    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    last_error: Exception | None = None

    for model in _groq_models():
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT.format(text=text)},
            ],
            "temperature": 0.0,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }

        for attempt in range(MAX_RETRIES):
            try:
                with httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
                    response = client.post(GROQ_CHAT_URL, headers=headers, json=payload)
            except httpx.RequestError as exc:
                last_error = exc
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                break

            if response.status_code == 200:
                body = response.json()
                try:
                    return body["choices"][0]["message"]["content"].strip()
                except (KeyError, IndexError, TypeError):
                    last_error = TranslationError(f"Unexpected Groq response: {body}")
                    break

            detail = _error_detail(response)

            if response.status_code == 401:
                raise TranslationError(
                    f"Groq rejected GROQ_API_KEY (401 {detail}). Fix the key before retrying."
                )

            last_error = TranslationError(f"Groq {model} failed ({response.status_code} {detail})")

            if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue

            break

    raise last_error or TranslationError("Groq translation failed")


def _translate_with_gemini(text: str) -> str:
    if not settings.GEMINI_API_KEY:
        raise TranslationError("GEMINI_API_KEY is not set")

    headers = {"x-goog-api-key": settings.GEMINI_API_KEY}
    payload = {
        "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\n" + USER_PROMPT.format(text=text)}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": MAX_OUTPUT_TOKENS,
            "topP": 1.0,
        },
    }
    last_error: Exception | None = None

    for model in _gemini_models():
        url = f"{GEMINI_BASE}/{model}:generateContent"

        for attempt in range(MAX_RETRIES):
            try:
                with httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
                    response = client.post(url, headers=headers, json=payload)
            except httpx.RequestError as exc:
                last_error = exc
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                break

            if response.status_code == 200:
                body = response.json()
                try:
                    return body["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (KeyError, IndexError, TypeError):
                    last_error = TranslationError(f"Unexpected Gemini response: {body}")
                    break

            detail = _error_detail(response)
            last_error = TranslationError(f"Gemini {model} failed ({response.status_code} {detail})")

            if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue

            break

    raise last_error or TranslationError("Gemini translation failed")


def translate_text(text: str, source_lang: str = "en", target_lang: str = "ha") -> str:
    # Groq first: it is the account already in use for Whisper and has working quota.
    # Gemini is attempted only if Groq is unavailable.
    errors: list[str] = []

    if settings.GROQ_API_KEY:
        try:
            return _translate_with_groq(text)
        except Exception as exc:  # noqa: BLE001 - fall through to the next provider
            errors.append(f"groq: {exc}")

    if settings.GEMINI_API_KEY:
        try:
            return _translate_with_gemini(text)
        except Exception as exc:  # noqa: BLE001 - collect and report at the end
            errors.append(f"gemini: {exc}")

    if not errors:
        raise TranslationError(
            "No translation provider configured. Set GROQ_API_KEY (preferred) or GEMINI_API_KEY."
        )

    raise TranslationError("All translation providers failed -> " + " | ".join(errors))


def translate_segments(segments: list, source_lang: str = "en", target_lang: str = "ha") -> list:
    combined = " ".join(seg["text"] for seg in segments if seg["text"].strip())
    translated = translate_text(combined, source_lang, target_lang)
    return [{"start": 0.0, "end": 0.0, "text": translated}]
