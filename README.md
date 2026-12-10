# Hausa Translator Backend API (v2.0)

A production-grade, fully decoupled FastAPI backend featuring three modular processing pipelines. It is designed for CPU hosting such as Render, uses hosted AI APIs for inference, and persists job metadata to PostgreSQL.

---

## 🚀 Key Features

*   **Clean Separation of Concerns:** Rigid domain layering (`models`, `schema`, `crud`, `services`, and `api/endpoints`) ensures maximum maintainability and code clarity.
*   **Fully Decoupled Architecture:** Users can chain outputs or run individual pipeline stages completely standalone.
*   **No In-Memory Dependencies:** Built on PostgreSQL using SQLAlchemy and Alembic, allowing infinite application scaling and seamless recovery on restarts.
*   **Decoupled Audio Extraction:** Stage 1 is fully decoupled. You can download and extract audio from public URLs (YouTube, Vimeo, etc.) OR upload raw video files directly to the server.
*   **Interactive Transcription & Translation Flow:** Stage 2 is split into distinct, modular operations. Transcribe English audio to English text, review or copy it, and then submit it for segment-by-segment Hausa translation preserving all timestamps.
*   **Robust Security:** Endpoint operations are protected via custom `X-API-KEY` authorization headers.
*   **CPU-Friendly Inference:** Groq Whisper handles transcription, Gemini handles translation, and gTTS handles Hausa speech without loading large models on the web server.

---

## 📂 Codebase Directory Layout

```
english_to_hausa/
├── api/
│   ├── endpoints/
│   │   ├── video_to_audio.py    # URL extraction & Direct file upload pipelines
│   │   ├── translate.py         # Groq transcription & Gemini translation pipelines
│   │   └── tts.py               # Hausa speech synthesis pipeline
│   └── deps.py                  # API Key security validation & DB dependency injection
├── crud/
│   └── job.py                   # Complete CRUD operations mapping job status, progress, and results
├── models/
│   ├── config.py                # Pydantic Settings parsing environment parameters
│   ├── database.py              # PostgreSQL database engine and session configurations
│   └── job.py                   # SQLAlchemy declarative model representing the 'jobs' table
├── schema/
│   ├── api_schemas.py           # Pydantic schemas validating API requests/responses
│   └── job_schemas.py           # Pydantic schemas serializing SQLAlchemy database records
├── services/
│   ├── audio_extractor.py       # Decoupled WAV audio extraction service using FFmpeg
│   ├── downloader.py            # External video downloading service using yt-dlp
│   ├── file_manager.py          # Secure path management and job workspace cleanup
│   ├── transcriber.py           # Groq Whisper speech-to-text client
│   ├── translator.py            # Gemini English-to-Hausa translation client
│   └── tts_generator.py         # Hausa text-to-speech generation
├── migrations/                  # Alembic database migrations tracking schemas
├── main.py                      # Core FastAPI application initialization, lifespans, and health metrics
├── route.py                     # Centralized aggregation and mounting of endpoint routers
├── pyproject.toml               # Python project configuration and package definitions
└── .env                         # Environment settings containing database connection strings & secrets
```

---

## ⚡ Deployment to Render

Deploy the repository as a Render Web Service using the included `Dockerfile`, then configure these environment variables:
```ini
HOST=0.0.0.0
PORT=8000
DEBUG=false
API_KEY=your-super-secure-custom-api-key
DATABASE_URL=postgresql://postgres:[YOUR-CLEAN-PASSWORD]@db.luupxtsvhbvvufloqruf.supabase.co:5432/postgres?sslmode=require
GROQ_API_KEY=gsk_your_groq_api_key
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GEMINI_API_KEY=your_gemini_api_key
STORAGE_DIR=./downloads
```

Create a free Groq API key at <https://console.groq.com/keys>. The audio URL supplied to the transcription endpoint must be publicly accessible so Groq can fetch it directly.

Run the database migrations before serving traffic:
```bash
uv run alembic upgrade head
```

---

## 🛠️ Local API Testing & Development

If you'd like to run a local dev environment:
1. Update `.env` to point to a local PostgreSQL cluster (or local Docker container).
2. Run database migrations:
   ```bash
   uv run alembic upgrade head
   ```
3. Run the development server:
   ```bash
   uv run uvicorn main:app --reload
   ```
4. Access interactive API documentation at: `http://localhost:8000/docs`.

---

## 🛡️ Secure Authorization Check
All background mutations and status endpoints (`POST` & `GET`) require the following header:
```http
X-API-KEY: <your-configured-api-key>
```
*(Public file download routes for processed audios do not require keys so your frontend can stream files cleanly).*
