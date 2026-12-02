"""Central settings for ForwardCheck. Change model IDs and endpoint paths HERE only."""
import os

# --- Nexus AI connection (values come from environment / Colab secrets, never hard-coded) ---
NEXUS_BASE_URL = os.getenv("NEXUS_BASE_URL", "https://nexusapi.navigatelabs.ai").rstrip("/")
NEXUS_API_KEY = os.getenv("NEXUS_API_KEY", "")
NEXUS_AUTH_HEADER = os.getenv("NEXUS_AUTH_HEADER", "Authorization")   # e.g. "x-api-key" if Nexus uses that
NEXUS_AUTH_PREFIX = os.getenv("NEXUS_AUTH_PREFIX", "Bearer ")          # set to "" if no prefix is needed

# Endpoint paths (OpenAI-style defaults). CONFIRM these against the Nexus docs from your institute.
PATHS = {
    "chat": os.getenv("NEXUS_PATH_CHAT", "/chat/completions"),
    "embed": os.getenv("NEXUS_PATH_EMBED", "/embeddings"),
    "stt": os.getenv("NEXUS_PATH_STT", "/audio/transcriptions"),
    "tts": os.getenv("NEXUS_PATH_TTS", "/audio/speech"),
}

# Model IDs (suggested in Problem Statement 15). Use the exact IDs shown in your Nexus dashboard.
MODELS = {
    "vision": os.getenv("MODEL_VISION", "claude-haiku-5-5"),
    "extract": os.getenv("MODEL_EXTRACT", "claude-haiku-5-5"),
    "verify": os.getenv("MODEL_VERIFY", "claude-haiku-5-5"),
    "verify_alt": os.getenv("MODEL_VERIFY_ALT", "gpt-5-nano"),   # used for the model comparison
    "reply": os.getenv("MODEL_REPLY", "gpt-5-nano"),
    "stt": os.getenv("MODEL_STT", "whisper-1"),
    "embed": os.getenv("MODEL_EMBED", "text-embedding-3-small"),
    "tts": os.getenv("MODEL_TTS", "polly-standard"),
}

# Polly standard voice per language. Check which voices Nexus exposes; Punjabi has no Polly voice,
# so Punjabi replies get Punjabi text + Hindi audio (shown in the UI).
TTS_VOICES = {"hi": "Aditi", "en": "Aditi", "hinglish": "Aditi", "pa": "Aditi", "other": "Aditi"}
TTS_LANG_FALLBACK = {"pa": "hi", "other": "en"}

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "pa": "Punjabi (Gurmukhi script)",
    "hinglish": "Hinglish (Hindi written in Roman script)",
    "other": "English",
}

# --- Business rules enforced in code ---
LIMITS = {
    "max_image_mb": 5,
    "max_audio_mb": 10,
    "max_text_chars": 4000,
    "max_claims": 6,
    "top_k": 3,
    "min_sim": float(os.getenv("MIN_SIM", "0.35")),  # below this, skip the LLM and return Not Covered
    "min_quote_words": 4,
    "reply_words": {"en": 90, "default": 70},
    "audio_max_s": 45.0,
    "timeout_s": 60,
    "retries": 2,
    "chunk_words": 150,
    "chunk_overlap": 30,
}

VERDICTS = ["Supported", "Contradicted", "Not Covered by Our Sources"]
NOT_COVERED = "Not Covered by Our Sources"

DB_PATH = os.getenv("FC_DB", "data/forwardcheck.db")
SOURCE_DIR = os.getenv("FC_SOURCE_DIR", "source_pack")
AUDIO_OUT_DIR = "data/audio"
