# How runbook retrieval works

The agent's `search_runbooks` tool finds the runbook excerpts most useful for an alert. There are
three retrievers, switched by `AGENTSCOPE_RETRIEVAL`:

| mode | what it does | needs |
|---|---|---|
| `bm25` (default) | keyword search | nothing, runs offline |
| `hybrid` | keyword + meaning search, fused | Postgres with pgvector, Ollama `nomic-embed-text` |
| `hybrid+rerank` | the same, then a model reorders the top candidates | the above plus the chat model |

If Postgres or the embedding model is down, `hybrid` falls back to BM25 with a log warning, so
an investigation never fails because the database is down.

## The pipeline

```
query
  |-- BM25 (keywords)      -> ranked list A      exact words: "x509", "OOMKilled"
  |-- pgvector (meaning)   -> ranked list B      paraphrases: "stock numbers are old"
  v
Reciprocal Rank Fusion     score = sum over lists of 1 / (60 + rank)
  v
LLM rerank (optional)      a model reads the top 6 against the query and orders them
  v
top-k chunks
```

1. **BM25** counts how often the query's words appear in each chunk, boosting rare words.
   Precise on exact tokens, blind to synonyms.
2. **Embeddings** turn each chunk and the query into a vector (`nomic-embed-text`, 768 numbers).
   Chunks live in the `runbook_chunks` table with an HNSW index; search is `ORDER BY embedding <=> query`
   (cosine distance). Finds meaning, can miss exact tokens.
3. **RRF** merges the two lists using only ranks, so BM25 scores and cosine scores (different scales)
   need no normalising. A chunk high in both lists wins.
4. **Rerank** is slower and sharper: a model sees the query and the candidate text together.
   It runs on 6 candidates only. If it fails, the fused order is kept and a note says so.

The table is re-embedded only when a chunk or the embedding model changes (a content hash is stored).

## See it

```bash
agentscope index                                          # sync runbooks into pgvector
agentscope retrieve "inventory numbers on the site are old" --rerank   # one query, every stage
agentscope retrieval-eval --rerank --name retrieval_eval  # 20 labelled queries, all modes
```

`retrieve` prints one row per chunk with its rank in each stage (BM25, vector, similarity, RRF
score, rerank, final), so you can watch a chunk move.

## Recorded result (`results/retrieval_eval.json`)

20 queries from `data/retrieval_queries.json`: 8 reuse the runbook's own words ("lexical"), 12 describe
the same thing in different words ("paraphrase"). Reranker: local qwen2.5:14b.

| mode | hit@1 | hit@2 | MRR | paraphrase hit@2 |
|---|---|---|---|---|
| bm25 | 0.65 | 0.80 | 0.74 | 0.67 |
| vector | 0.85 | 0.90 | 0.90 | 0.83 |
| hybrid (RRF) | 0.80 | 0.85 | 0.86 | 0.75 |
| hybrid + rerank | 0.85 | 0.90 | 0.90 | 0.83 |

What this says, and does not say:

- All modes get every lexical query right. BM25's weakness is paraphrases (0.67 vs 0.83).
- Plain RRF fusion did **not** beat vector search alone here. BM25 returns confident wrong answers on
  paraphrases, and fusion lets them in. Rerank recovers the loss.
- Hybrid's real value is the lexical side, where a vector model can miss exact error codes. This
  runbook set is too small and too clean to show that, so do not read "hybrid = vector" as general.
- Two queries fail in every mode ("out-of-date security credential" -> TLS runbook, and the
  inventory one). Those chunks are short and the query vocabulary is ambiguous. Open
  `results/retrieval_eval.json` to see the ranks per stage.
- n=20, one reranker, one run. Treat differences of one query (0.05) as noise.
