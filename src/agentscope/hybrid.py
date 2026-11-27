"""Hybrid retrieval: keyword search + meaning search, fused, then reranked.

Why both? Keyword search (BM25) is exact: it finds "OOMKilled" or "x509" instantly but misses
paraphrases. Embedding search finds meaning ("stock counts are stale" ~ "consumer lag") but can
miss exact tokens and error codes. Each is wrong in different places, so we run both.

The pipeline, one box per stage you can see in `agentscope retrieve --explain`:

    query
      |-- BM25 (keywords)      -> ranked list A
      |-- pgvector (meaning)   -> ranked list B
      v
    Reciprocal Rank Fusion      -> one list. score = sum over lists of 1 / (60 + rank)
      v
    LLM rerank (optional)       -> a model reads the top candidates against the query and
                                   orders them. Slow but precise, so only on a short list.
      v
    top-k chunks
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from agentscope.data import RunbookChunk
from agentscope.embeddings import Embedder
from agentscope.llm import structured
from agentscope.pgstore import PgVectorStore
from agentscope.retrieval import BM25Index

log = logging.getLogger(__name__)

RRF_K = 60  # standard constant: damps the gap between rank 1 and rank 2
POOL = 8  # candidates taken from each retriever
RERANK_TOP = 6  # candidates the reranker sees


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Chunks near the top of any list score high; chunks near the top
    of both lists score highest. It needs only ranks, so BM25 and cosine scores (different
    scales) can be combined without normalising them."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Hit:
    chunk_id: int
    chunk: RunbookChunk
    bm25_rank: int | None = None
    vector_rank: int | None = None
    vector_sim: float | None = None
    fused_score: float = 0.0
    fused_rank: int | None = None
    rerank_rank: int | None = None
    final_rank: int = 0


@dataclass
class Retrieval:
    query: str
    mode: str
    hits: list[Hit] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RunbookChunk]) -> list[int]:
        """Return candidate indexes, best first."""
        ...


class RerankOrder(BaseModel):
    order: list[int] = Field(description="Candidate numbers, most relevant to the query first")


RERANK_PROMPT = """You rank on-call runbook excerpts for relevance to an incident query.
Return every candidate number, most useful for resolving the query first."""


class LLMReranker:
    def __init__(self, llm: BaseChatModel, structured_method: str | None = None) -> None:
        self._ranker = structured(llm, RerankOrder, structured_method)

    def rerank(self, query: str, candidates: list[RunbookChunk]) -> list[int]:
        listing = "\n\n".join(
            f"[{i}] ({c.source}) {c.text[:400]}" for i, c in enumerate(candidates)
        )
        result = self._ranker.invoke(
            [("system", RERANK_PROMPT), ("human", f"QUERY: {query}\n\nCANDIDATES:\n{listing}")],
            {"run_name": "rerank", "tags": ["rerank"]},
        )
        assert isinstance(result, RerankOrder)
        return clean_order(result.order, len(candidates))


def clean_order(order: list[int], n: int) -> list[int]:
    """Trust the model's ordering but not its bookkeeping: drop bad or repeated numbers and
    append anything it forgot, in the original order."""
    seen: list[int] = []
    for i in order:
        if 0 <= i < n and i not in seen:
            seen.append(i)
    return seen + [i for i in range(n) if i not in seen]


class HybridRetriever:
    def __init__(
        self,
        chunks: tuple[RunbookChunk, ...],
        bm25: BM25Index,
        store: PgVectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ) -> None:
        self._chunks = chunks
        self._bm25 = bm25
        self._store = store
        self._embedder = embedder
        self._reranker = reranker

    def index(self) -> bool:
        return self._store.sync(self._chunks, self._embedder)

    def _bm25_ranking(self, query: str) -> list[int]:
        return _positions(self._chunks, [c for c, _ in self._bm25.search(query, k=POOL)])

    def retrieve(self, query: str, k: int = 2, *, rerank: bool = True) -> Retrieval:
        bm25_ids = self._bm25_ranking(query)
        vec = self._store.search(self._embedder.embed_query(query), POOL)
        vec_ids = [i for i, _ in vec]
        sims = dict(vec)

        hits: dict[int, Hit] = {}

        def hit(i: int) -> Hit:
            return hits.setdefault(i, Hit(chunk_id=i, chunk=self._chunks[i]))

        for rank, i in enumerate(bm25_ids, start=1):
            hit(i).bm25_rank = rank
        for rank, i in enumerate(vec_ids, start=1):
            h = hit(i)
            h.vector_rank, h.vector_sim = rank, sims[i]
        fused = rrf([bm25_ids, vec_ids])
        for rank, (i, score) in enumerate(fused, start=1):
            hits[i].fused_score, hits[i].fused_rank = score, rank

        ordered = [hits[i] for i, _ in fused]
        mode = "hybrid"
        notes: list[str] = []
        if rerank and self._reranker is not None and len(ordered) > 1:
            pool = ordered[:RERANK_TOP]
            try:
                order = self._reranker.rerank(query, [h.chunk for h in pool])
            except Exception as exc:  # a failed reranker must not fail the retrieval
                log.warning("rerank failed, keeping fused order: %s", exc)
                notes.append(f"rerank failed ({type(exc).__name__}); kept fused order")
            else:
                reranked = [pool[i] for i in order]
                for rank, h in enumerate(reranked, start=1):
                    h.rerank_rank = rank
                ordered = reranked + ordered[RERANK_TOP:]
                mode = "hybrid+rerank"
        for rank, h in enumerate(ordered, start=1):
            h.final_rank = rank
        return Retrieval(query=query, mode=mode, hits=ordered[:k], notes=notes)


def vector_only(
    chunks: tuple[RunbookChunk, ...],
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    k: int,
) -> Retrieval:
    hits = []
    for rank, (i, sim) in enumerate(store.search(embedder.embed_query(query), k), start=1):
        hits.append(
            Hit(chunk_id=i, chunk=chunks[i], vector_rank=rank, vector_sim=sim, final_rank=rank)
        )
    return Retrieval(query=query, mode="vector", hits=hits)


def _positions(chunks: tuple[RunbookChunk, ...], found: list[RunbookChunk]) -> list[int]:
    """Index of each found chunk in `chunks`, matched by value.

    Not by id(): LangGraph runs tool calls in parallel threads, and on the first call two threads
    can each build their own copy of the dataset (lru_cache does not lock while computing), so the
    BM25 index and the caller can hold equal but distinct chunk objects.
    """
    by_value: dict[RunbookChunk, int] = {}
    for i, c in enumerate(chunks):
        by_value.setdefault(c, i)
    return [by_value[c] for c in found]


def bm25_only(chunks: tuple[RunbookChunk, ...], bm25: BM25Index, query: str, k: int) -> Retrieval:
    found = [c for c, _ in bm25.search(query, k=k)]
    hits = []
    for rank, (c, i) in enumerate(zip(found, _positions(chunks, found), strict=True), start=1):
        hits.append(Hit(chunk_id=i, chunk=c, bm25_rank=rank, final_rank=rank))
    return Retrieval(query=query, mode="bm25", hits=hits)


def as_dict(r: Retrieval) -> dict[str, Any]:
    return {
        "query": r.query,
        "mode": r.mode,
        "notes": r.notes,
        "hits": [
            {
                "source": h.chunk.source,
                "chunk_id": h.chunk_id,
                "bm25_rank": h.bm25_rank,
                "vector_rank": h.vector_rank,
                "vector_sim": None if h.vector_sim is None else round(h.vector_sim, 3),
                "fused_rank": h.fused_rank,
                "rerank_rank": h.rerank_rank,
                "final_rank": h.final_rank,
            }
            for h in r.hits
        ],
    }
