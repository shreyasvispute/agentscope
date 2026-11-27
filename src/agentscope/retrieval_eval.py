"""Score each retrieval mode on labelled queries, and record what every stage did.

Each query in data/retrieval_queries.json names the runbook that should answer it, and whether
the query reuses the runbook's own words ("lexical") or only its meaning ("paraphrase").
Metrics, per mode:
  hit@1  the right runbook is the top result
  hit@2  the right runbook is in the top 2 (what the agent actually sees)
  MRR    mean of 1/rank of the right runbook (1.0 = always first; 0.5 = typically second)
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentscope.hybrid import HybridRetriever, Retrieval, as_dict, bm25_only, vector_only
from agentscope.retrieval import BM25Index

POOL_K = 10
MODES = ("bm25", "vector", "hybrid", "hybrid+rerank")


def load_queries(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [{k: str(v) for k, v in row.items()} for row in data]


def rank_of(retrieval: Retrieval, source: str) -> int | None:
    for pos, h in enumerate(retrieval.hits, start=1):
        if h.chunk.source == source:
            return pos
    return None


def metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    return {
        "n": float(len(ranks)),
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@2": sum(r is not None and r <= 2 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def run(
    queries: list[dict[str, str]],
    retriever: HybridRetriever,
    *,
    modes: tuple[str, ...] = MODES,
    progress: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    chunks, bm25, store, embedder = (
        retriever._chunks,  # noqa: SLF001
        retriever._bm25,  # noqa: SLF001
        retriever._store,  # noqa: SLF001
        retriever._embedder,  # noqa: SLF001
    )
    assert isinstance(bm25, BM25Index)
    rows: list[dict[str, Any]] = []
    for q in queries:
        text, want = q["query"], q["source"]
        row: dict[str, Any] = {"query": text, "want": want, "kind": q["kind"], "modes": {}}
        for mode in modes:
            if mode == "bm25":
                r = bm25_only(chunks, bm25, text, POOL_K)
            elif mode == "vector":
                r = vector_only(chunks, store, embedder, text, POOL_K)
            else:
                r = retriever.retrieve(text, POOL_K, rerank=mode == "hybrid+rerank")
            row["modes"][mode] = {"rank": rank_of(r, want), **as_dict(r)}
            if mode == "hybrid+rerank" and r.mode != "hybrid+rerank":
                row["modes"][mode]["rerank_failed"] = True
        progress(f"{text[:60]}: " + " ".join(f"{m}={row['modes'][m]['rank']}" for m in modes))
        rows.append(row)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for group in ("all", "lexical", "paraphrase"):
        picked = [r for r in rows if group == "all" or r["kind"] == group]
        summary[group] = {m: metrics([r["modes"][m]["rank"] for r in picked]) for m in modes}
    failed = sum(1 for r in rows if r["modes"].get("hybrid+rerank", {}).get("rerank_failed", False))
    return {"modes": list(modes), "summary": summary, "rerank_failures": failed, "rows": rows}


def render(result: dict[str, Any]) -> str:
    modes: list[str] = result["modes"]
    out: list[str] = []
    if result.get("rerank_failures"):
        out.append(
            f"WARNING: rerank failed on {result['rerank_failures']} queries; those rows used the "
            "fused order, so the hybrid+rerank numbers are NOT a real rerank result."
        )
    for group, by_mode in result["summary"].items():
        n = int(next(iter(by_mode.values()))["n"])
        out.append(f"\n{group} queries (n={n})")
        out.append(f"{'mode':<16}{'hit@1':>8}{'hit@2':>8}{'MRR':>8}")
        for m in modes:
            s = by_mode[m]
            out.append(f"{m:<16}{s['hit@1']:>8.2f}{s['hit@2']:>8.2f}{s['mrr']:>8.2f}")
    misses = defaultdict(list)
    for row in result["rows"]:
        for m in modes:
            rk = row["modes"][m]["rank"]
            if rk is None or rk > 2:
                misses[m].append(row["query"])
    out.append("\nqueries where the right runbook was not in the top 2:")
    for m in modes:
        out.append(f"  {m}: {len(misses[m])}")
        out.extend(f"    - {q}" for q in misses[m])
    return "\n".join(out)


def render_explain(retrieval: Retrieval) -> str:
    """One query, stage by stage: who found what, at which rank, and what the fusion did."""
    lines = [f"query: {retrieval.query}", f"mode:  {retrieval.mode}", ""]
    lines.append(
        f"{'runbook':<30}{'BM25':>6}{'vector':>8}{'sim':>7}{'RRF':>8}{'rerank':>8}{'final':>7}"
    )
    for h in retrieval.hits:

        def cell(v: int | None) -> str:
            return "-" if v is None else str(v)

        sim = "-" if h.vector_sim is None else f"{h.vector_sim:.2f}"
        lines.append(
            f"{h.chunk.source:<30}{cell(h.bm25_rank):>6}{cell(h.vector_rank):>8}{sim:>7}"
            f"{h.fused_score:>8.4f}{cell(h.rerank_rank):>8}{h.final_rank:>7}"
        )
    lines.extend(f"note: {n}" for n in retrieval.notes)
    return "\n".join(lines)
