"""Reranker: a cross-encoder reads the question with each candidate chunk and re-orders them."""
from __future__ import annotations

import threading

from sentence_transformers import CrossEncoder

from app.embeddings import load_local_model


class Reranker:
    """Scores (question, chunk) pairs together, which is slower but more precise
    than comparing two separately made vectors. Runs locally on the CPU."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self._model = load_local_model(model_name, lambda: CrossEncoder(model_name, device=device))
        # The tokenizer is not safe to call from several threads at once.
        self._lock = threading.Lock()

    def rerank(self, question: str, candidates: list[dict], top_k: int) -> list[dict]:
        """Return the top_k candidates the model judges most relevant, best first."""
        if not candidates:
            return []
        pairs = [(question, candidate["text"]) for candidate in candidates]
        with self._lock:
            scores = self._model.predict(pairs)
        order = sorted(range(len(candidates)), key=lambda i: float(scores[i]), reverse=True)
        return [candidates[i] for i in order[:top_k]]
