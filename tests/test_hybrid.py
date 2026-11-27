"""Hybrid retrieval logic with a fake vector store and a fake reranker. No database, no network."""

from __future__ import annotations

import pytest

from agentscope import search as search_mod
from agentscope.data import RunbookChunk, load_dataset
from agentscope.hybrid import (
    HybridRetriever,
    Retrieval,
    as_dict,
    bm25_only,
    clean_order,
    rrf,
)
from agentscope.retrieval import BM25Index
from agentscope.retrieval_eval import metrics, rank_of, render_explain

CHUNKS = (
    RunbookChunk("pool.md", "connection pool exhausted active equals max connections"),
    RunbookChunk("kafka.md", "consumer group lag poison message stale stock counts"),
    RunbookChunk("tls.md", "x509 certificate expired handshake failure"),
)


class FakeStore:
    def __init__(self, ranking: list[int]) -> None:
        self.ranking = ranking

    def sync(self, chunks: object, embedder: object) -> bool:
        return False

    def search(self, query_vec: list[float], k: int) -> list[tuple[int, float]]:
        return [(i, 0.9 - 0.1 * n) for n, i in enumerate(self.ranking[:k])]


class FakeEmbedder:
    model = "fake"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0]


class FakeReranker:
    def __init__(self, order: list[int] | Exception) -> None:
        self.order = order

    def rerank(self, query: str, candidates: list[RunbookChunk]) -> list[int]:
        if isinstance(self.order, Exception):
            raise self.order
        return self.order


def _retriever(vector: list[int], reranker: FakeReranker | None = None) -> HybridRetriever:
    return HybridRetriever(
        CHUNKS,
        BM25Index(CHUNKS),
        FakeStore(vector),  # type: ignore[arg-type]
        FakeEmbedder(),
        reranker,
    )


def test_rrf_rewards_agreement_between_lists() -> None:
    fused = rrf([[1, 2], [3, 2]])
    assert [i for i, _ in fused][0] == 2  # second in both beats first in only one list
    assert dict(fused)[2] == pytest.approx(2 / 62)


def test_rrf_includes_items_found_by_only_one_retriever() -> None:
    assert {i for i, _ in rrf([[1], [2]])} == {1, 2}


def test_rrf_ties_are_broken_deterministically() -> None:
    assert [i for i, _ in rrf([[5], [3]])] == [3, 5]


def test_clean_order_repairs_model_mistakes() -> None:
    assert clean_order([2, 2, 9, -1, 0], 4) == [2, 0, 1, 3]


def test_vector_finds_what_keywords_miss() -> None:
    # No word in this query appears in the kafka chunk, so BM25 returns nothing for it.
    query = "inventory numbers are old"
    assert bm25_only(CHUNKS, BM25Index(CHUNKS), query, 2).hits == []
    result = _retriever(vector=[1, 0, 2]).retrieve(query, k=1)
    assert result.hits[0].chunk.source == "kafka.md"
    assert result.hits[0].bm25_rank is None and result.hits[0].vector_rank == 1


def test_keywords_still_win_exact_tokens() -> None:
    result = _retriever(vector=[0, 1, 2]).retrieve("x509 certificate", k=3)
    assert result.hits[0].chunk.source == "tls.md"


def test_hit_records_every_stage() -> None:
    result = _retriever(vector=[1, 0, 2], reranker=FakeReranker([0, 1, 2])).retrieve(
        "consumer lag", k=2
    )
    assert result.mode == "hybrid+rerank"
    top = result.hits[0]
    assert top.bm25_rank is not None and top.vector_rank is not None
    assert top.fused_rank is not None and top.rerank_rank == 1 and top.final_rank == 1
    assert "kafka.md" in render_explain(result)


def test_rerank_can_reorder_the_fused_list() -> None:
    plain = _retriever(vector=[1, 0, 2]).retrieve("consumer lag", k=3)
    first = plain.hits[0].chunk_id
    flipped = _retriever(vector=[1, 0, 2], reranker=FakeReranker([2, 1, 0])).retrieve(
        "consumer lag", k=3
    )
    assert flipped.hits[0].chunk_id != first


def test_failed_rerank_keeps_fused_order_and_says_so() -> None:
    plain = _retriever(vector=[1, 0, 2]).retrieve("consumer lag", k=3)
    broken = _retriever(vector=[1, 0, 2], reranker=FakeReranker(RuntimeError("429"))).retrieve(
        "consumer lag", k=3
    )
    assert broken.mode == "hybrid"
    assert [h.chunk_id for h in broken.hits] == [h.chunk_id for h in plain.hits]
    assert any("rerank failed" in n for n in broken.notes)


def test_rerank_can_be_switched_off_per_call() -> None:
    r = _retriever(vector=[1, 0, 2], reranker=FakeReranker([2, 1, 0]))
    assert r.retrieve("consumer lag", k=3, rerank=False).mode == "hybrid"


def test_as_dict_is_json_ready() -> None:
    import json

    r = _retriever(vector=[1, 0, 2]).retrieve("consumer lag", k=2)
    json.dumps(as_dict(r))


def test_metrics() -> None:
    m = metrics([1, 2, None, 1])
    assert m["hit@1"] == 0.5 and m["hit@2"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0 + 1) / 4)


def test_rank_of_missing_source_is_none() -> None:
    assert rank_of(Retrieval("q", "bm25"), "x.md") is None


def test_retrieval_mode_defaults_to_offline_bm25(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTSCOPE_RETRIEVAL", raising=False)
    assert search_mod.retrieval_mode() == "bm25"
    monkeypatch.setenv("AGENTSCOPE_RETRIEVAL", "nonsense")
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        search_mod.retrieval_mode()


def test_hybrid_unavailable_falls_back_to_bm25(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTSCOPE_RETRIEVAL", "hybrid")
    search_mod._hybrid.cache_clear()

    def boom(with_rerank: bool) -> HybridRetriever:
        raise ConnectionError("postgres is down")

    monkeypatch.setattr(search_mod, "build_hybrid", boom)
    result = search_mod.search("connection pool exhausted", k=2)
    assert result.mode == "bm25"
    assert result.hits[0].chunk.source == "db_connection_pool.md"
    search_mod._hybrid.cache_clear()


def test_every_labelled_query_points_at_a_real_runbook() -> None:
    import json

    from agentscope.config import DATA_DIR

    sources = {c.source for c in load_dataset().runbook_chunks}
    queries = json.loads((DATA_DIR / "retrieval_queries.json").read_text())
    assert len(queries) >= 20
    assert {q["source"] for q in queries} <= sources
    assert {q["kind"] for q in queries} == {"lexical", "paraphrase"}


def test_bm25_only_matches_chunks_by_value_not_identity() -> None:
    # Two threads can build separate copies of the dataset; equal chunks must still be found.
    from agentscope.data import RunbookChunk
    from agentscope.hybrid import bm25_only
    from agentscope.retrieval import BM25Index

    a = (RunbookChunk("a.md", "pool exhausted database"), RunbookChunk("b.md", "disk full"))
    b = (RunbookChunk("a.md", "pool exhausted database"), RunbookChunk("b.md", "disk full"))
    assert a[0] is not b[0]
    result = bm25_only(b, BM25Index(a), "database pool", 1)
    assert [h.chunk_id for h in result.hits] == [0]
