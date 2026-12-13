import os
import time

import httpx

from models.config import settings

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
# Used only when discovery is unavailable; Groq retires models regularly, so the
# live /models list is the source of truth.
GROQ_FALLBACK_MODELS = ["llama-3.3-70b-versatile"]

# Non-chat models exposed by /models that cannot do translation.
_EXCLUDED_MODEL_HINTS = (
    "whisper",
    "tts",
    "guard",
    "embed",
    "audio",
    "vision",
    "playai",
    "orpheus",
)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
# Gemini is only used when its project has working quota (paid tier).
GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]

SYSTEM_PROMPT = (
    "You are a professional translator. Translate English text to Hausa "
    "(the Chadic language spoken in Nigeria and Niger). Return ONLY the Hausa "
    "translation, with no explanations, notes, or English text."
)

USER_PROMPT = "English: {text}\nHausa:"

MAX_RETRIES = 3
MAX_OUTPUT_TOKENS = 4096
MAX_GROQ_CANDIDATES = 3
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_groq_model_cache: list[str] | None = None


class TranslationError(RuntimeError):
    """Raised when every configured provider/model fails."""


def _rank_groq_model(model_id: str) -> tuple:
    """Prefer capable general-purpose Llama models over small/experimental ones."""
    mid = model_id.lower()
    score = 0
    if "llama" in mid:
        score += 100
    if "versatile" in mid:
        score += 40
    if "70b" in mid:
        score += 30
    elif "32b" in mid:
        score += 25
    elif "8b" in mid:
        score += 10
    if "instruct" in mid or "chat" in mid:
        score += 10
    if "preview" in mid:
        score -= 5
    return (-score, mid)


def _discover_groq_models() -> list[str]:
    """Ask Groq which chat models this key can actually use."""
    global _groq_model_cache
    if _groq_model_cache:
        return _groq_model_cache

    try:
        with httpx.Client(timeout=httpx.Timeout(20.0, connect=10.0)) as client:
            response = client.get(
                GROQ_MODELS_URL,
                headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
            )
        if response.status_code != 200:
            return list(GROQ_FALLBACK_MODELS)
        items = response.json().get("data", [])
        # Groq keeps retired models in the list with active=false; calling those
        # returns 404 "does not exist or you do not have access to it".
        ids = [
            item.get("id", "")
            for item in items
            if isinstance(item, dict) and item.get("active", True) is not False
        ]
    except (httpx.RequestError, ValueError):
        return list(GROQ_FALLBACK_MODELS)

    usable: list[str] = []
    for model_id in ids:
        if not model_id or model_id in usable:
            continue
        if any(hint in model_id.lower() for hint in _EXCLUDED_MODEL_HINTS):
            continue
        usable.append(model_id)

    if not usable:
        return list(GROQ_FALLBACK_MODELS)

    usable.sort(key=_rank_groq_model)
    _groq_model_cache = usable[:MAX_GROQ_CANDIDATES]
    return _groq_model_cache


def _groq_models() -> list[str]:
    override = os.getenv("GROQ_TRANSLATION_MODELS", "").strip()
    if override:
        return [model.strip() for model in override.split(",") if model.strip()]
    return _discover_groq_models()


def _gemini_models() -> list[str]:
    override = os.getenv("GEMINI_MODELS", "").strip()
    if override:
        return [model.strip() for model in override.split(",") if model.strip()]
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
    failures: list[str] = []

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
                failures.append(f"{model}: {exc}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                break

            if response.status_code == 200:
                body = response.json()
                try:
                    return body["choices"][0]["message"]["content"].strip()
                except (KeyError, IndexError, TypeError):
                    failures.append(f"{model}: unexpected response shape")
                    break

            detail = _error_detail(response)

            if response.status_code == 401:
                raise TranslationError(
                    f"Groq rejected GROQ_API_KEY (401 {detail}). Fix the key before retrying."
                )

            failures.append(f"{model}: {response.status_code} {detail}")

            if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue

            break

    raise TranslationError("; ".join(failures) or "Groq translation failed")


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
    failures: list[str] = []

    for model in _gemini_models():
        url = f"{GEMINI_BASE}/{model}:generateContent"

        for attempt in range(MAX_RETRIES):
            try:
                with httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
                    response = client.post(url, headers=headers, json=payload)
            except httpx.RequestError as exc:
                failures.append(f"{model}: {exc}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                break

            if response.status_code == 200:
                body = response.json()
                try:
                    return body["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (KeyError, IndexError, TypeError):
                    failures.append(f"{model}: unexpected response shape")
                    break

            detail = _error_detail(response)
            failures.append(f"{model}: {response.status_code} {detail}")

            # 403 is project-wide (no free tier / billing missing): stop trying models.
            if response.status_code in (401, 403):
                raise TranslationError("; ".join(failures))

            if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue

            break

    raise TranslationError("; ".join(failures) or "Gemini translation failed")


def translate_text(text: str, source_lang: str = "en", target_lang: str = "ha") -> str:
    # Groq first: it is the account already in use for Whisper and has working quota.
    # Gemini is attempted only if Groq fails, and only works on a paid-tier project.
    errors: list[str] = []

    if settings.GROQ_API_KEY:
        try:
            return _translate_with_groq(text)
        except Exception as exc:  # noqa: BLE001 - fall through to the next provider
            errors.append(f"groq -> {exc}")

    if settings.GEMINI_API_KEY:
        try:
            return _translate_with_gemini(text)
        except Exception as exc:  # noqa: BLE001 - collect and report at the end
            errors.append(f"gemini -> {exc}")

    if not errors:
        raise TranslationError(
            "No translation provider configured. Set GROQ_API_KEY (preferred) or GEMINI_API_KEY."
        )

    raise TranslationError("All translation providers failed | " + " | ".join(errors))


def translate_segments(segments: list, source_lang: str = "en", target_lang: str = "ha") -> list:
    combined = " ".join(seg["text"] for seg in segments if seg["text"].strip())
    translated = translate_text(combined, source_lang, target_lang)
    return [{"start": 0.0, "end": 0.0, "text": translated}]
