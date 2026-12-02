"""Embedding pipeline: turns text into vectors with a free local Hugging Face model."""
from __future__ import annotations

import os
import threading

import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

from app.cache import TTLCache


def load_local_model(model_name: str, factory):
    """Load a model from this computer, with a clear message if it was never downloaded."""
    try:
        return factory()
    except Exception as exc:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise RuntimeError(
                f"Could not load '{model_name}' from this computer. Run 'python download_models.py' "
                "once while connected to the internet, then try again."
            ) from exc
        raise


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1 so that inner product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class EmbeddingService:
    """Loads the embedding model once and caches query embeddings."""

    def __init__(self, model_name: str, device: str = "cpu", query_cache_size: int = 2048) -> None:
        self.model_name = model_name
        self._model = load_local_model(
            model_name,
            lambda: HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True},
            ),
        )
        # The tokenizer is not safe to call from several threads at once.
        self._lock = threading.Lock()
        self.query_cache = TTLCache(max_items=query_cache_size, ttl_seconds=None)
        self.dimension = int(self.embed_query("dimension probe").shape[0])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed many chunks. Returns an array of shape (len(texts), dimension)."""
        with self._lock:
            vectors = self._model.embed_documents(texts)
        return _normalize(np.asarray(vectors, dtype="float32"))

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one question. Repeated questions are served from the cache."""
        key = " ".join(text.lower().split())
        cached = self.query_cache.get(key)
        if cached is not None:
            return cached
        with self._lock:
            vector = self._model.embed_query(text)
        vector = _normalize(np.asarray([vector], dtype="float32"))[0]
        self.query_cache.set(key, vector)
        return vector
