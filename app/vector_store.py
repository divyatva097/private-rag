"""FAISS vector store with hybrid search: meaning (vectors) plus exact words (BM25)."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np

from app.keyword_index import BM25Index

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
RRF_K = 60  # standard constant for reciprocal rank fusion


class FaissVectorStore:
    """An exact inner-product FAISS index plus the text and metadata of every chunk.

    Vectors are normalized before they arrive here, so the inner product that
    FAISS returns is the cosine similarity (1.0 = same meaning, 0 = unrelated).
    A BM25 keyword index over the same chunks is kept in memory beside it.
    """

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[dict] = []
        self.keywords = BM25Index([])
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, vectors: np.ndarray, chunks: list[dict]) -> None:
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"Expected vectors of shape (n, {self.dimension}), got {vectors.shape}")
        if vectors.shape[0] != len(chunks):
            raise ValueError("The number of vectors and chunks must match")
        with self._lock:
            self.index.add(vectors)
            self.chunks.extend(chunks)
            self.keywords = BM25Index([chunk["text"] for chunk in self.chunks])

    def remove_sources(self, sources: set[str]) -> int:
        """Drop every chunk that came from the given files. Returns how many were dropped."""
        with self._lock:
            keep = [
                position
                for position, chunk in enumerate(self.chunks)
                if chunk["metadata"].get("source") not in sources
            ]
            removed = len(self.chunks) - len(keep)
            if removed:
                index = faiss.IndexFlatIP(self.dimension)
                if keep:
                    vectors = np.vstack([self.index.reconstruct(position) for position in keep])
                    index.add(np.ascontiguousarray(vectors, dtype="float32"))
                self.index = index
                self.chunks = [self.chunks[position] for position in keep]
                self.keywords = BM25Index([chunk["text"] for chunk in self.chunks])
            return removed

    def sources(self) -> set[str]:
        """The names of the files that have at least one chunk in the index."""
        with self._lock:
            return {str(chunk["metadata"].get("source")) for chunk in self.chunks}

    def chunks_from(self, sources: set[str], query_vector: np.ndarray | None = None) -> list[dict]:
        """Every chunk of the given files, in reading order.

        With a query vector, each chunk also carries its cosine similarity to the question.
        """
        with self._lock:
            query = None
            if query_vector is not None:
                query = np.ascontiguousarray(query_vector, dtype="float32").reshape(-1)
            results = []
            for position, chunk in enumerate(self.chunks):
                if chunk["metadata"].get("source") in sources:
                    score = float(self.index.reconstruct(position) @ query) if query is not None else 0.0
                    results.append({"text": chunk["text"], "metadata": chunk["metadata"], "score": score})
            return results

    def hybrid_search(self, question: str, query_vector: np.ndarray, fetch_k: int) -> list[dict]:
        """Return up to fetch_k candidate chunks, best first.

        FAISS proposes the chunks closest in meaning and BM25 the chunks sharing
        the question's exact words (names, codes, numbers). The two ranked lists
        are merged with reciprocal rank fusion, so a chunk found by both wins.
        Every result carries its cosine similarity to the question as "score".
        """
        with self._lock:
            if not self.chunks:
                return []
            query = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
            limit = min(fetch_k, len(self.chunks))

            scores, positions = self.index.search(query, limit)
            vector_hits = [
                (int(position), float(score))
                for score, position in zip(scores[0], positions[0])
                if position >= 0
            ]
            keyword_hits = self.keywords.search(question, limit)

            fused: dict[int, float] = {}
            for hits in (vector_hits, keyword_hits):
                for rank, (position, _) in enumerate(hits, start=1):
                    fused[position] = fused.get(position, 0.0) + 1.0 / (RRF_K + rank)

            similarity = dict(vector_hits)
            results = []
            for position in sorted(fused, key=lambda item: (-fused[item], item))[:limit]:
                if position not in similarity:  # found by keywords only
                    similarity[position] = float(self.index.reconstruct(position) @ query[0])
                chunk = self.chunks[position]
                results.append(
                    {
                        "text": chunk["text"],
                        "metadata": chunk["metadata"],
                        "score": similarity[position],
                    }
                )
            return results

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with self._lock:
            faiss.write_index(self.index, str(folder / INDEX_FILE))
            (folder / CHUNKS_FILE).write_text(
                json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8"
            )

    @staticmethod
    def exists(folder: Path) -> bool:
        return (folder / INDEX_FILE).exists() and (folder / CHUNKS_FILE).exists()

    @classmethod
    def load(cls, folder: Path) -> "FaissVectorStore":
        index = faiss.read_index(str(folder / INDEX_FILE))
        chunks = json.loads((folder / CHUNKS_FILE).read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            raise ValueError("The saved index and chunk list do not match; run ingestion again")
        store = cls(index.d)
        store.index = index
        store.chunks = chunks
        store.keywords = BM25Index([chunk["text"] for chunk in chunks])
        return store
