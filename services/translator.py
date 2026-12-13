"""English -> Hausa translation via Groq.

- Models are discovered from ``/openai/v1/models`` once per process, because
  Groq retires model IDs.
- Text is split into balanced chunks at word boundaries so no tiny tail chunk is
  created and each request fits the model's output budget.
- Instructions live in the user message: Groq recommends this for gpt-oss
  reasoning models, and it keeps the prompt portable across providers.
- If a chunk comes back empty, looping, or much shorter than the source, it is
  retried once, then split in half and translated piece by piece.
"""

import bisect
import os
import re
import time

import httpx

from models.config import settings

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS_URL = "https://api.groq.com/openai/v1/models"

# Best available first; models missing from /models are skipped automatically.
# gpt-oss-20b comes before qwen because qwen's 1000 output-tokens/minute free
# limit cannot carry a full chunk.
PREFERRED_MODELS = ("gpt-oss-120b", "gpt-oss-20b", "qwen3.8-27b", "qwen3-32b")

# /models also lists models that cannot translate.
_EXCLUDED = ("whisper", "tts", "orpheus", "guard", "allam", "embed", "audio", "vision")

INSTRUCTIONS = """You are a native Hausa translator and writer from Kano, Nigeria.
Translate the English text into natural, spoken Standard Hausa that a narrator can read aloud.

Rules:
- Translate every sentence, in order, completely. Never summarize or merge.
- Write natural Hausa sentence structure, not literal English word order. If Hausa has an idiom for the idea, use the idiom.
- Keep deliberate repetition: if the speaker repeats a phrase for emphasis, repeat it in Hausa as well.
- Use standard Hausa orthography, including ɓ, ɗ and ƙ.
- Keep names, places and numbers unchanged.
- Add nothing: no headings, no notes, no English.
- Output only the Hausa translation."""

CHUNK_CHARS = 2000
# Hard floor: below this share of the source word count the model summarized
# instead of translating. Retries and splitting usually fix it before this.
MIN_COVERAGE = 0.5
MAX_OUTPUT_TOKENS = 1400
MAX_RETRIES = 3
AMBIENT_TEMPERATURE = 0.5
RETRYABLE = {429, 500, 502, 503, 504}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_PREFIX_RE = re.compile(r"^(?:hausa|translation|fassara)\s*[:\-\u2013]\s*", re.IGNORECASE)

_model_cache: list[str] | None = None


class TranslationError(RuntimeError):
    """Raised when no configured model can translate the text."""


def _discover_models() -> list[str]:
    """Return the usable chat models for this key, best first."""
    global _model_cache
    if _model_cache:
        return _model_cache

    try:
        with httpx.Client(timeout=httpx.Timeout(20.0, connect=10.0)) as client:
            response = client.get(
                MODELS_URL, headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"}
            )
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
    """Split into near-equal chunks on word boundaries, never mid-word.

    Greedy filling leaves a tiny tail chunk (e.g. 2000 + 300), which is what
    caused a short chunk to be judged "summarized". Splitting proportionally
    at character offsets snapped to word boundaries keeps the chunks even.
    """
    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    words = text.split()
    count = -(-len(text) // limit)  # ceil
    if count > len(words):
        return [text]

    # prefix[i] = length of " ".join(words[:i])
    prefix = [0] * (len(words) + 1)
    for i, word in enumerate(words, start=1):
        prefix[i] = prefix[i - 1] + len(word) + (1 if i > 1 else 0)

    cuts = [0]
    for i in range(1, count):
        target = prefix[-1] * i / count
        cut = bisect.bisect_left(prefix, target)
        # Always leave at least one word for every remaining chunk.
        cut = max(cuts[-1] + 1, min(cut, len(words) - (count - i)))
        cuts.append(cut)
    cuts.append(len(words))

    return [" ".join(words[cuts[i] : cuts[i + 1]]) for i in range(count)]


def _max_tokens(chunk: str) -> int:
    # Hausa runs ~1.2x the source word count; this stays close to the real need
    # so Groq's per-minute output budget is not wasted on unused headroom.
    return min(MAX_OUTPUT_TOKENS, max(256, len(chunk) // 3 + 150))


def _messages(text: str, strict: bool = False) -> list[dict]:
    content = f"{INSTRUCTIONS}\n\nEnglish text:\n{text}"
    if strict:
        content += (
            "\n\nTranslate every sentence in full. "
            "Do not summarize, merge or skip any part, including repeated phrases."
        )
    return [{"role": "user", "content": content}]


def _clean(text: str) -> str:
    return _PREFIX_RE.sub("", (text or "").strip()).strip().strip('"').strip("'").strip()


def _reject_reason(translation: str, source: str) -> str | None:
    """Return why an output is unusable, or None if it is acceptable."""
    if not translation.strip():
        return "empty output"

    words = translation.split()
    if len(words) >= 40 and len(set(words)) / len(words) < 0.30:
        return "repetitive loop"

    source_words = len(source.split())
    if source_words >= 15 and len(words) < MIN_COVERAGE * source_words:
        return f"summarized ({len(words)} words for {source_words} source words)"

    return None


def _retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = re.search(r"try again in ([\d.]+)\s*s", response.text, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _chat(model: str, messages: list[dict], max_tokens: int, temperature: float) -> str:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "max_completion_tokens": max_tokens,
    }
    # Translation needs no chain-of-thought; reasoning tokens would eat the
    # output budget and can leave the visible content empty.
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"
        payload["include_reasoning"] = False
    elif "qwen" in model:
        payload["reasoning_effort"] = "none"

    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = "request failed"
    waited = False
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
                return response.json()["choices"][0]["message"].get("content") or ""
            except (KeyError, IndexError, TypeError, AttributeError) as exc:
                raise TranslationError("unexpected Groq response") from exc

        detail = _error_detail(response)
        if response.status_code == 401:
            raise TranslationError(f"Groq rejected GROQ_API_KEY (401 {detail})")

        last_error = f"{response.status_code} {detail}"

        if response.status_code == 429 and not waited:
            wait = _retry_after(response)
            if wait is not None and 0 < wait <= 45:
                waited = True
                time.sleep(wait)
                continue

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


def _translate_chunk(model: str, chunk: str, allow_split: bool = True) -> str:
    """Translate one chunk; retry, then split, rather than failing the job."""
    reason = "unknown"
    for strict in (False, True):
        translation = _clean(
            _chat(model, _messages(chunk, strict), _max_tokens(chunk), AMBIENT_TEMPERATURE)
        )
        reason = _reject_reason(translation, chunk)
        if reason is None:
            return translation

    words = chunk.split()
    if allow_split and len(words) >= 40:
        middle = len(words) // 2
        halves = (" ".join(words[:middle]), " ".join(words[middle:]))
        return " ".join(_translate_chunk(model, half, allow_split=False) for half in halves)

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
        return [
            {"start": group[0].get("start", 0.0), "end": group[0].get("end", 0.0), "text": translation}
        ]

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
