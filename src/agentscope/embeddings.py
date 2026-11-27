"""Text embeddings. Local by default (Ollama), so retrieval needs no key and no cloud.

An embedding turns a piece of text into a list of numbers so that texts with similar meaning
land close together. That is what lets "the stock numbers on the site are old" find a runbook
about "consumer lag" even though they share no words.
"""

from __future__ import annotations

import os
from typing import Protocol

from langchain_ollama import OllamaEmbeddings

DEFAULT_EMBED_MODEL = "nomic-embed-text"
OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """nomic-embed-text wants a task prefix: documents and queries are embedded differently."""

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, base_url: str | None = None) -> None:
        self.model = model
        self._client = OllamaEmbeddings(model=model, base_url=base_url or OLLAMA_DEFAULT_URL)
        self._nomic = "nomic" in model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = "search_document: " if self._nomic else ""
        return self._client.embed_documents([prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        prefix = "search_query: " if self._nomic else ""
        return self._client.embed_query(prefix + text)


def make_embedder() -> Embedder:
    return OllamaEmbedder(
        model=os.environ.get("AGENTSCOPE_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        base_url=os.environ.get("OLLAMA_BASE_URL") or os.environ.get("AGENTSCOPE_EMBED_BASE_URL"),
    )
