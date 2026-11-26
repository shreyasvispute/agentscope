"""Runbook retrieval. Lexical BM25 for now; hybrid BM25 + embeddings comes in the retrieval step."""

from __future__ import annotations

import math
import re
from collections import Counter

from agentscope.data import RunbookChunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "why",
        "with",
        "do",
        "does",
        "should",
        "we",
        "you",
        "i",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, chunks: tuple[RunbookChunk, ...], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._docs = [Counter(tokenize(c.text)) for c in chunks]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._lengths else 1.0
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 2) -> list[tuple[RunbookChunk, float]]:
        q_terms = tokenize(query)
        scored: list[tuple[RunbookChunk, float]] = []
        for chunk, doc, length in zip(self._chunks, self._docs, self._lengths, strict=True):
            score = 0.0
            for term in q_terms:
                tf = doc.get(term, 0)
                if not tf or term not in self._idf:
                    continue
                norm = (
                    tf
                    * (self._k1 + 1)
                    / (tf + self._k1 * (1 - self._b + self._b * length / self._avg_len))
                )
                score += self._idf[term] * norm
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
