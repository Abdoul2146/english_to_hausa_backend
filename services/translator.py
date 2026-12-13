"""English -> Hausa translation.

Groq is the primary provider (same account already used for Whisper); Gemini is
only a fallback for projects that have working quota.

The model is chosen at runtime from ``/openai/v1/models`` because Groq retires
model IDs regularly. Every response is validated before it is returned: LLMs
occasionally degenerate into repetition loops or drift into a different African
language (Yoruba being the usual suspect), and that must never reach the user.

Long input is split into sentence-aligned chunks so a single request cannot blow
the token budget or trigger runaway generation.
"""

import os
import re
import time

import httpx

from models.config import settings

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

# Used only when discovery is unavailable.
GROQ_FALLBACK_MODELS = ["llama-3.3-70b-versatile"]

# Non-chat models exposed by /models that cannot translate.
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

# Substring -> score. Models that are stronger on low-resource languages win.
# Only models actually present in /models can match, so this list is safe.
_MODEL_PREFERENCES = (
    ("gpt-oss-120b", 150),
    ("kimi-k2", 140),
    ("llama-3.3-70b", 130),
    ("llama-4", 115),
    ("qwen3-32b", 105),
    ("qwen-3-32b", 105),
    ("deepseek", 85),
    ("70b", 60),
    ("32b", 50),
    ("17b", 40),
    ("8b", 20),
    ("instant", -15),
    ("3b", -20),
    ("1b", -30),
)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
# Gemini is only used when its project has working quota (paid tier).
GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]

SYSTEM_PROMPT = (
    "You are a professional English to Hausa translator.\n"
    "Rules:\n"
    "1. Write only in Hausa (Harshen Hausa) using Latin script.\n"
    "2. Never answer the text, explain it, or add notes. Translate it.\n"
    "3. Never switch to Yoruba, Igbo, Swahili, Arabic or English.\n"
    "4. Translate every sentence exactly once. Never repeat a sentence or phrase.\n"
    "5. Keep names, numbers and meaning unchanged.\n"
    "6. Output the Hausa translation only."
)

# Few-shot turns anchor the target language and its orthography. Without them the
# model sometimes drifts to another language that shares the Latin script.
FEW_SHOT = [
    ("Good morning. How are you?", "Ina kwana. Yaya kake?"),
    ("Thank you very much.", "Na gode sosai."),
    ("I want to learn Hausa.", "Ina so in koyi Hausa."),
    ("Why not now?", "Me ya sa ba yanzu ba?"),
    ("Why not you?", "Me ya sa ba kai ba?"),
    ("Let us go now.", "Mu tafi yanzu."),
]

USER_TEMPLATE = "Translate this English text to Hausa. Output only the Hausa translation:\n\n{text}"
STRICT_SUFFIX = (
    "\n\nIMPORTANT: Hausa only. Do not repeat any sentence. "
    "Do not write Yoruba, Igbo, Swahili or English."
)

MAX_RETRIES = 3
MAX_OUTPUT_TOKENS = 4096
MAX_GROQ_CANDIDATES = 4
CHUNK_CHAR_LIMIT = 1500
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Hausa writes ɓ ɗ ƙ; Yoruba writes ẹ ọ ṣ. The two sets do not overlap.
_YORUBA_LETTERS = re.compile(r"[ẹọṣẸỌṢ]")
_WORD_RE = re.compile(r"[0-9A-Za-z\u0180\u0257\u0199'\u0253]+", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_PREFIX_RE = re.compile(
    r"^(?:hausa(?:\s+translation)?|translation|fassara)\s*[:\-\u2013]\s*",
    flags=re.IGNORECASE,
)

_groq_model_cache: list[str] | None = None


class TranslationError(RuntimeError):
    """Raised when every configured provider/model fails."""


def _rank_groq_model(model_id: str) -> tuple:
    mid = model_id.lower()
    score = 0
    for needle, weight in _MODEL_PREFERENCES:
        if needle in mid:
            score += weight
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


def _chunk_text(text: str, limit: int = CHUNK_CHAR_LIMIT) -> list[str]:
    """Split on sentence boundaries so each chunk stays under ``limit`` chars."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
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


def _clean_output(raw: str) -> str:
    text = (raw or "").strip()
    text = _PREFIX_RE.sub("", text)
    text = text.strip().strip('"').strip("'").strip()
    return text


def _repetition_reason(text: str) -> str | None:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 40:
        return None

    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < 0.30:
        return f"repetitive output (unique word ratio {unique_ratio:.2f})"

    counts: dict[tuple, int] = {}
    for index in range(len(words) - 2):
        gram = (words[index], words[index + 1], words[index + 2])
        counts[gram] = counts.get(gram, 0) + 1
    worst = max(counts.values()) if counts else 0
    if worst >= 6:
        return f"repetitive output (a 3-word phrase repeated {worst} times)"
    return None


def _guard_reason(translation: str, source: str) -> str | None:
    """Return why a translation is unusable, or None when it looks sane."""
    text = translation.strip()
    if not text:
        return "empty translation"
    if text.lower() == source.strip().lower() and len(source.split()) > 6:
        return "output is identical to the source (not translated)"
    if len(_YORUBA_LETTERS.findall(text)) >= 2:
        return "output looks like Yoruba (contains ẹ/ọ/ṣ), not Hausa"
    reason = _repetition_reason(text)
    if reason:
        return reason
    if len(text) > 8 * len(source) + 400:
        return "output far longer than input (runaway generation)"
    return None


def _max_tokens_for(chunk: str) -> int:
    return min(MAX_OUTPUT_TOKENS, max(512, len(chunk) + 256))


def _build_messages(chunk: str, strict: bool = False) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for source, target in FEW_SHOT:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(text=source)})
        messages.append({"role": "assistant", "content": target})
    user = USER_TEMPLATE.format(text=chunk)
    if strict:
        user += STRICT_SUFFIX
    messages.append({"role": "user", "content": user})
    return messages


def _groq_completion(
    headers: dict,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
        # Kept low: Hausa legitimately repeats words like "da", "na", "ya", so a
        # strong penalty distorts the translation. Loops are caught by _guard_reason.
        "frequency_penalty": 0.2,
        "presence_penalty": 0.1,
        "max_tokens": max_tokens,
    }

    last_error: str = "Groq request failed"
    for attempt in range(MAX_RETRIES):
        try:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
                response = client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        except httpx.RequestError as exc:
            last_error = f"network error: {exc}"
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            raise TranslationError(last_error) from exc

        if response.status_code == 200:
            body = response.json()
            try:
                return body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise TranslationError("unexpected Groq response shape") from exc

        detail = _error_detail(response)

        if response.status_code == 401:
            raise TranslationError(f"Groq rejected GROQ_API_KEY (401 {detail})")

        last_error = f"{response.status_code} {detail}"

        if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
            time.sleep(2 ** attempt)
            continue
        raise TranslationError(last_error)

    raise TranslationError(last_error)


def _translate_with_groq_model(text: str, model: str, headers: dict) -> str:
    chunks = _chunk_text(text)
    if not chunks:
        return ""

    translated: list[str] = []
    for index, chunk in enumerate(chunks):
        accepted: str | None = None
        reason: str | None = None

        # Attempt 1 is deterministic-ish; attempt 2 raises temperature and adds a
        # strict instruction because greedy decoding is what usually loops.
        for temperature in (0.2, 0.7):
            raw = _groq_completion(
                headers,
                model,
                _build_messages(chunk, strict=temperature > 0.2),
                temperature,
                _max_tokens_for(chunk),
            )
            candidate = _clean_output(raw)
            reason = _guard_reason(candidate, chunk)
            if reason is None:
                accepted = candidate
                break

        if accepted is None:
            raise TranslationError(reason or "unusable output")

        translated.append(accepted)
        if index < len(chunks) - 1:
            time.sleep(0.3)

    return " ".join(translated)


def _translate_with_gemini(text: str) -> str:
    if not settings.GEMINI_API_KEY:
        raise TranslationError("GEMINI_API_KEY is not set")

    headers = {"x-goog-api-key": settings.GEMINI_API_KEY}
    prompt = SYSTEM_PROMPT + "\n\n" + USER_TEMPLATE.format(text=text)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": MAX_OUTPUT_TOKENS,
            "topP": 0.9,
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
                    candidate = _clean_output(body["candidates"][0]["content"]["parts"][0]["text"])
                except (KeyError, IndexError, TypeError):
                    failures.append(f"{model}: unexpected response shape")
                    break
                reason = _guard_reason(candidate, text)
                if reason:
                    failures.append(f"{model}: {reason}")
                    break
                return candidate

            detail = _error_detail(response)
            failures.append(f"{model}: {response.status_code} {detail}")

            # 403 is project-wide (no free tier / billing missing).
            if response.status_code in (401, 403):
                raise TranslationError("; ".join(failures))

            if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue

            break

    raise TranslationError("; ".join(failures) or "Gemini translation failed")


def translate_text_detailed(
    text: str, source_lang: str = "en", target_lang: str = "ha"
) -> tuple[str, str]:
    """Translate and report which provider/model produced the result."""
    text = (text or "").strip()
    if not text:
        raise TranslationError("Nothing to translate")

    errors: list[str] = []

    if settings.GROQ_API_KEY:
        headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        for model in _groq_models():
            try:
                return _translate_with_groq_model(text, model, headers), f"groq/{model}"
            except TranslationError as exc:
                errors.append(f"groq/{model}: {exc}")

    if settings.GEMINI_API_KEY:
        try:
            return _translate_with_gemini(text), f"gemini/{_gemini_models()[0]}"
        except Exception as exc:  # noqa: BLE001 - collect and report
            errors.append(f"gemini: {exc}")

    if not errors:
        raise TranslationError(
            "No translation provider configured. Set GROQ_API_KEY (preferred) or GEMINI_API_KEY."
        )

    raise TranslationError("All translation providers failed | " + " | ".join(errors))


def translate_text(text: str, source_lang: str = "en", target_lang: str = "ha") -> str:
    return translate_text_detailed(text, source_lang, target_lang)[0]


def _group_segments(segments: list, limit: int = CHUNK_CHAR_LIMIT) -> list[list]:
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


def _distribute(translated: str, group: list) -> list:
    """Spread a group translation back over the original segment timestamps."""
    if len(group) == 1:
        return [
            {
                "start": group[0].get("start", 0.0),
                "end": group[0].get("end", 0.0),
                "text": translated,
            }
        ]

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(translated) if s.strip()]
    if len(sentences) == len(group):
        parts = sentences
    else:
        lengths = [max(1, len(str(segment.get("text", "")))) for segment in group]
        total = sum(lengths)
        words = translated.split()
        parts = []
        consumed = 0
        for index, length in enumerate(lengths):
            if index == len(lengths) - 1:
                chunk = words[consumed:]
            else:
                take = max(1, round(len(words) * (length / total)))
                chunk = words[consumed : consumed + take]
                consumed += len(chunk)
            parts.append(" ".join(chunk))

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
        translated.extend(_distribute(text, group))

    return translated, ", ".join(dict.fromkeys(engines))


def translate_segments(segments: list, source_lang: str = "en", target_lang: str = "ha") -> list:
    return translate_segments_detailed(segments, source_lang, target_lang)[0]
