"""Central configuration. Every value can be overridden in the .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app import BASE_DIR


def _path(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else BASE_DIR / value


@dataclass(frozen=True)
class Settings:
    # Paths
    data_dir: Path
    storage_dir: Path
    max_upload_mb: int
    # Embeddings and retrieval
    embedding_model: str
    reranker_model: str
    embedding_device: str
    chunk_size: int
    chunk_overlap: int
    fetch_k: int
    top_k: int
    min_score: float
    # Reading text from images
    ocr_languages: str
    ocr_min_confidence: float
    tesseract_cmd: str
    # Local LLM (Ollama)
    ollama_model: str
    ollama_base_url: str
    ollama_num_ctx: int
    llm_temperature: float
    llm_max_tokens: int
    max_concurrent_llm_calls: int
    # Security
    session_idle_minutes: int
    session_max_hours: int
    login_max_attempts: int
    login_lockout_minutes: int
    rate_limit_per_minute: int
    # Caching
    cache_ttl_seconds: int
    cache_max_items: int


@lru_cache
def get_settings() -> Settings:
    return Settings(
        data_dir=_path("DATA_DIR", "data"),
        storage_dir=_path("STORAGE_DIR", "storage"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2").strip(),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        fetch_k=int(os.getenv("FETCH_K", "20")),
        top_k=int(os.getenv("TOP_K", "4")),
        min_score=float(os.getenv("MIN_SCORE", "0.2")),
        ocr_languages=os.getenv("OCR_LANGUAGES", "eng").strip() or "eng",
        ocr_min_confidence=float(os.getenv("OCR_MIN_CONFIDENCE", "60")),
        tesseract_cmd=os.getenv("TESSERACT_CMD", "").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        max_concurrent_llm_calls=int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "2")),
        session_idle_minutes=int(os.getenv("SESSION_IDLE_MINUTES", "30")),
        session_max_hours=int(os.getenv("SESSION_MAX_HOURS", "12")),
        login_max_attempts=int(os.getenv("LOGIN_MAX_ATTEMPTS", "5")),
        login_lockout_minutes=int(os.getenv("LOGIN_LOCKOUT_MINUTES", "5")),
        rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")),
        cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "600")),
        cache_max_items=int(os.getenv("CACHE_MAX_ITEMS", "512")),
    )
