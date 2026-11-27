"""Chooses how `search_runbooks` retrieves, from AGENTSCOPE_RETRIEVAL.

    bm25            keyword search only (default; offline, no database)
    hybrid          BM25 + pgvector embeddings, fused with RRF
    hybrid+rerank   the same, then a model reorders the top candidates

If hybrid is requested but Postgres or the embedding model is unreachable, search falls back to
BM25 and says so, rather than failing the investigation.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from agentscope.config import ModelConfig
from agentscope.data import RunbookChunk, load_dataset
from agentscope.hybrid import HybridRetriever, LLMReranker, Retrieval, bm25_only
from agentscope.retrieval import BM25Index

log = logging.getLogger(__name__)
MODES = ("bm25", "hybrid", "hybrid+rerank")


def retrieval_mode() -> str:
    mode = os.environ.get("AGENTSCOPE_RETRIEVAL", "bm25").strip().lower()
    if mode not in MODES:
        raise ValueError(f"unknown retrieval mode {mode!r}; choose from {', '.join(MODES)}")
    return mode


@lru_cache(maxsize=1)
def bm25_index() -> BM25Index:
    return BM25Index(load_dataset().runbook_chunks)


def build_hybrid(with_rerank: bool) -> HybridRetriever:
    from agentscope.embeddings import make_embedder
    from agentscope.llm import make_chat_model
    from agentscope.pgstore import PgVectorStore

    cfg = ModelConfig.from_env()
    reranker = (
        LLMReranker(make_chat_model(cfg), structured_method=cfg.structured_method)
        if with_rerank
        else None
    )
    retriever = HybridRetriever(
        load_dataset().runbook_chunks, bm25_index(), PgVectorStore(), make_embedder(), reranker
    )
    retriever.index()
    return retriever


@lru_cache(maxsize=1)
def _hybrid(with_rerank: bool) -> HybridRetriever | None:
    try:
        return build_hybrid(with_rerank)
    except Exception as exc:  # database or embedding model down
        log.warning("hybrid retrieval unavailable, using BM25: %s", exc)
        return None


def search(query: str, k: int = 2) -> Retrieval:
    chunks = load_dataset().runbook_chunks
    mode = retrieval_mode()
    if mode != "bm25":
        retriever = _hybrid(mode == "hybrid+rerank")
        if retriever is not None:
            try:
                return retriever.retrieve(query, k, rerank=mode == "hybrid+rerank")
            except Exception as exc:
                log.warning("hybrid search failed, using BM25: %s", exc)
    return bm25_only(chunks, bm25_index(), query, k)


def format_hits(chunks: list[RunbookChunk]) -> str:
    if not chunks:
        return "no runbook matched that query"
    return "\n\n".join(f"[source: {c.source}]\n{c.text}" for c in chunks)
