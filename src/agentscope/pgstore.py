"""Vector store on Postgres + pgvector.

One table, one row per runbook chunk: the text, a hash of the text, and its embedding. Search is
`ORDER BY embedding <=> query` (cosine distance) backed by an HNSW index. The table is rebuilt
only when the chunks or the embedding model change, so starting the agent is cheap.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from agentscope.data import RunbookChunk
from agentscope.embeddings import Embedder

DEFAULT_DSN = "postgresql://agentscope@127.0.0.1:5433/agentscope"


def dsn_from_env() -> str:
    return os.environ.get("AGENTSCOPE_PG_DSN", DEFAULT_DSN)


def chunk_hash(chunk: RunbookChunk, model: str) -> str:
    return hashlib.sha256(f"{model}\n{chunk.source}\n{chunk.text}".encode()).hexdigest()[:16]


class PgVectorStore:
    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or dsn_from_env()

    def _connect(self) -> psycopg.Connection[Any]:
        conn = psycopg.connect(self._dsn, autocommit=True)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        return conn

    def sync(self, chunks: Sequence[RunbookChunk], embedder: Embedder) -> bool:
        """Make the table match `chunks`. Returns True if it had to re-embed."""
        want = [chunk_hash(c, embedder.model) for c in chunks]
        with self._connect() as conn:
            try:
                have = [r[0] for r in conn.execute("SELECT hash FROM runbook_chunks ORDER BY id")]
            except psycopg.errors.UndefinedTable:
                have = []
            if have == want:
                return False
            vectors = embedder.embed_documents([c.text for c in chunks])
            dim = len(vectors[0])
            with conn.transaction():
                conn.execute("DROP TABLE IF EXISTS runbook_chunks")
                conn.execute(
                    f"CREATE TABLE runbook_chunks (id int PRIMARY KEY, source text NOT NULL, "
                    f"body text NOT NULL, hash text NOT NULL, embedding vector({dim}) NOT NULL)"
                )
                for i, (chunk, h, vec) in enumerate(zip(chunks, want, vectors, strict=True)):
                    conn.execute(
                        "INSERT INTO runbook_chunks VALUES (%s, %s, %s, %s, %s)",
                        (i, chunk.source, chunk.text, h, vec),
                    )
                conn.execute(
                    "CREATE INDEX runbook_chunks_hnsw ON runbook_chunks "
                    "USING hnsw (embedding vector_cosine_ops)"
                )
        return True

    def search(self, query_vec: list[float], k: int) -> list[tuple[int, float]]:
        """Nearest chunks as (chunk id, cosine similarity), best first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, 1 - (embedding <=> %s::vector) FROM runbook_chunks "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (query_vec, query_vec, k),
            ).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]
