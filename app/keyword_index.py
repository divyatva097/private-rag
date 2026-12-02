"""Keyword search (BM25): finds chunks that share exact words with the question."""
from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 over a list of texts. Position i in the index is text i."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((position, frequency))
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return up to top_k (position, score) pairs, best first."""
        scores: dict[int, float] = defaultdict(float)
        total = len(self.lengths)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            # Rare words count for more than words found in most chunks.
            idf = math.log(1 + (total - len(posting) + 0.5) / (len(posting) + 0.5))
            for position, frequency in posting:
                length_ratio = self.lengths[position] / self.average_length
                norm = frequency + self.k1 * (1 - self.b + self.b * length_ratio)
                scores[position] += idf * frequency * (self.k1 + 1) / norm
        return heapq.nlargest(top_k, scores.items(), key=lambda item: (item[1], -item[0]))
