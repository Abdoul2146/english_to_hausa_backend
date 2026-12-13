"""English -> Hausa translation via Groq.

Design notes:
- Models are discovered from ``/openai/v1/models`` once per process, because
  Groq retires model IDs. A short preference list picks the best available one.
- Long transcripts are split into chunks at sentence boundaries, so each request
  fits comfortably in the model's budget and can be checked independently.
- Every chunk is validated for coverage: an LLM that summarizes instead of
  translating is the main failure mode, and a summarized chunk is shorter than
  the source, so it gets retried once before falling over to the next model.
"""

import os
import re
import time

import httpx

from models.config import settings

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS_URL = "https://api.groq.com/openai/v1/models"

# Best available first. Anything not present in /models is simply skipped.
PREFERRED_MODELS = ("gpt-oss-120b", "qwen3.8-27b", "gpt-oss-20b", "qwen3-32b")

# /models also lists models that cannot translate.
_EXCLUDED = ("whisper", "tts", "orpheus", "guard", "allam", "embed", "audio", "vision")

SYSTEM_PROMPT = (
    "You translate English into Hausa (Harshen Hausa, Latin script).\n"
    "Translate every sentence completely, in order, and keep the full meaning.\n"
    "Do not summarize, shorten, merge or omit anything.\n"
    "Keep names, numbers and tone unchanged.\n"
    "Output only the Hausa text."
)

CHUNK_CHARS = 2000
# A faithful translation keeps most of the source's words; below this the model
# summarized instead of translating.
MIN_COVERAGE = 0.65
MAX_RETRIES = 3
RETRYABLE = {429, 500, 502, 503, 504}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_PREFIX_RE = re.compile(r"^(?:hausa|translation|fassara)\s*[:\-\u2013]\s*", re.IGNORECASE)

_model_cache: list[str] | None = None


class TranslationError(RuntimeError):
    """Raised when no configured model can translate the text."""


def _discover_models() -> list[str]:
    """Return the best usable chat models for this key, best first."""
    global _model_cache
    if _model_cache:
        return _model_cache

    try:
        with httpx.Client(timeout=httpx.Timeout(20.0, connect=10.0)) as client:
            response = client.get(MODELS_URL, headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"})
        if response.status_code != 200:
            _model_cache = [PREFERRED_MODELS[0]]
            return _model_cache
        entries = response.json().get("data", [])
    except (httpx.RequestError, ValueError):
        _model_cache = [PREFERRED_MODELS[0]]
        return _model_cache

    available = [
        entry.get("id", "")
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("active", True) is not False
        and not any(bad in entry.get("id", "").lower() for bad in _EXCLUDED)
    ]

    ranked = [model for needle in PREFERRED_MODELS for model in available if needle in model]
    remaining = sorted(model for model in available if model not in ranked)
    _model_cache = list(dict.fromkeys(ranked + remaining))
    return _model_cache


def _models() -> list[str]:
    override = os.getenv("GROQ_TRANSLATION_MODELS", "").strip()
    if override:
        return [model.strip() for model in override.split(",") if model.strip()]
    return _discover_models()


def _chunk(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Split on sentence boundaries, then on word boundaries, never mid-word."""
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        sentence = sentence.strip()
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= limit:
            current = f"{current} {piece}"
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _clean(text: str) -> str:
    return _PREFIX_RE.sub("", (text or "").strip()).strip().strip('"').strip("'").strip()


def _unusable(translation: str, source: str) -> str | None:
    """Return why an output is not a usable translation, or None if it is."""
    if not translation.strip():
        return "empty output"

    words = translation.split()
    if len(words) >= 40 and len(set(words)) / len(words) < 0.30:
        return "repetitive loop"

    source_words = len(source.split())
    if source_words >= 15 and len(words) < MIN_COVERAGE * source_words:
        return f"summarized ({len(words)} words for {source_words} source words)"

    return None


def _chat(model: str, messages: list[dict], max_tokens: int, temperature: float) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = "request failed"
    for attempt in range(MAX_RETRIES):
        try:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
                response = client.post(CHAT_URL, headers=headers, json=payload)
        except httpx.RequestError as exc:
            last_error = f"network error: {exc}"
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            raise TranslationError(last_error) from exc

        if response.status_code == 200:
            try:
                return response.json()["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as exc:
                raise TranslationError("unexpected Groq response") from exc

        detail = _error_detail(response)
        if response.status_code == 401:
            raise TranslationError(f"Groq rejected GROQ_API_KEY (401 {detail})")

        last_error = f"{response.status_code} {detail}"
        if response.status_code in RETRYABLE and attempt < MAX_RETRIES - 1:
            time.sleep(2 ** attempt)
            continue
        raise TranslationError(last_error)

    raise TranslationError(last_error)


def _error_detail(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        if isinstance(error, dict):
            return f"{error.get('type', '')}: {error.get('message', '')}".strip(": ")
        return str(error)[:200]
    except ValueError:
        return response.text[:200]


def _translate_chunk(model: str, chunk: str) -> str:
    """Translate one chunk, retrying once if the model summarizes it."""
    base = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": chunk},
    ]
    strict = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{chunk}\n\nTranslate every sentence in full. Do not summarize or skip any part.",
        },
    ]
    max_tokens = min(4096, max(512, len(chunk) + 256))

    reason = "unknown"
    for messages, temperature in ((base, 0.3), (strict, 0.6)):
        translation = _clean(_chat(model, messages, max_tokens, temperature))
        reason = _unusable(translation, chunk)
        if reason is None:
            return translation

    raise TranslationError(reason)


def _translate_with_model(model: str, text: str) -> str:
    parts: list[str] = []
    chunks = _chunk(text)
    for index, chunk in enumerate(chunks):
        parts.append(_translate_chunk(model, chunk))
        if index < len(chunks) - 1:
            time.sleep(0.2)
    return " ".join(parts)


def translate_text_detailed(
    text: str, source_lang: str = "en", target_lang: str = "ha"
) -> tuple[str, str]:
    """Translate text and report which model produced it."""
    text = (text or "").strip()
    if not text:
        raise TranslationError("Nothing to translate")
    if not settings.GROQ_API_KEY:
        raise TranslationError("GROQ_API_KEY is not set")

    failures: list[str] = []
    for model in _models():
        try:
            return _translate_with_model(model, text), f"groq/{model}"
        except TranslationError as exc:
            failures.append(f"{model}: {exc}")

    raise TranslationError("Translation failed | " + " | ".join(failures))


def translate_text(text: str, source_lang: str = "en", target_lang: str = "ha") -> str:
    return translate_text_detailed(text, source_lang, target_lang)[0]


def _group_segments(segments: list, limit: int = CHUNK_CHARS) -> list[list]:
    groups: list[list] = []
    current: list = []
    size = 0
    for segment in segments:
        length = len(str(segment.get("text", "")))
        if current and size + length > limit:
            groups.append(current)
            current = []
            size = 0
        current.append(segment)
        size += length
    if current:
        groups.append(current)
    return groups


def _spread(translation: str, group: list) -> list:
    """Lay a group translation back over the original segment timestamps."""
    if len(group) == 1:
        return [{"start": group[0].get("start", 0.0), "end": group[0].get("end", 0.0), "text": translation}]

    sentences = [part.strip() for part in _SENTENCE_SPLIT.split(translation) if part.strip()]
    if len(sentences) == len(group):
        parts = sentences
    else:
        weights = [max(1, len(str(segment.get("text", "")))) for segment in group]
        total = sum(weights)
        words = translation.split()
        parts = []
        consumed = 0
        for index, weight in enumerate(weights):
            if index == len(weights) - 1:
                parts.append(" ".join(words[consumed:]))
            else:
                take = max(1, round(len(words) * weight / total))
                parts.append(" ".join(words[consumed : consumed + take]))
                consumed += take

    return [
        {"start": segment.get("start", 0.0), "end": segment.get("end", 0.0), "text": part}
        for segment, part in zip(group, parts)
    ]


def translate_segments_detailed(
    segments: list, source_lang: str = "en", target_lang: str = "ha"
) -> tuple[list, str]:
    items = [segment for segment in segments if str(segment.get("text", "")).strip()]
    if not items:
        return [], "none"

    translated: list = []
    engines: list[str] = []
    for group in _group_segments(items):
        source = " ".join(str(segment["text"]).strip() for segment in group)
        text, engine = translate_text_detailed(source, source_lang, target_lang)
        engines.append(engine)
        translated.extend(_spread(text, group))

    return translated, ", ".join(dict.fromkeys(engines))


def translate_segments(segments: list, source_lang: str = "en", target_lang: str = "ha") -> list:
    return translate_segments_detailed(segments, source_lang, target_lang)[0]
