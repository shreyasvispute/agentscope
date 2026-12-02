# AgentScope

An on-call triage agent with a human approval gate, and an eval harness that scores every change to it.

Given an alert, the agent reads logs, deploy history and runbooks, names the root cause, and, if a rollback looks right, **stops and asks a person**. The model has no rollback tool: the only path to rollback goes through an approval step that a human answers. Every prompt or model change is scored against 30 labelled alerts before it is trusted.

Built with LangGraph, LangChain, hybrid RAG (BM25 + pgvector), LangSmith and OpenTelemetry. It runs on a free local model (Ollama) or any free hosted OpenAI-compatible API. No cloud account needed.

This is a personal project. The services, logs and runbooks are synthetic, and it has not been run against production systems.

## How it works

```mermaid
flowchart LR
    A[Alert] --> I[investigate<br/>model picks tools]
    I -- tool calls --> T[tools<br/>get_logs / get_recent_deploys / search_runbooks]
    T --> I
    I -- done or cap reached --> D[diagnose<br/>structured Diagnosis]
    D -- needs_rollback = false --> R[report]
    D -- needs_rollback = true --> AP{approval<br/>human interrupt}
    AP -- no --> R
    AP -- yes --> RB[rollback]
```

| Piece | Role here |
|---|---|
| **LangGraph** | The state machine: tool loop with a hard cap of 8 calls, conditional routing, and `interrupt()` for the approval pause. The run resumes on the same `thread_id`. |
| **LangChain** | The model and tool plumbing: one chat-model factory for Ollama and OpenAI-compatible APIs, `@tool` definitions, `with_structured_output` for the final `Diagnosis`, text splitting and embeddings. |
| **RAG** | `search_runbooks` retrieves runbook excerpts. BM25 (keywords) and pgvector (meaning) are fused with Reciprocal Rank Fusion, with an optional LLM rerank. Falls back to BM25 if Postgres is down. |
| **LangSmith** | Traces for every node, tool call and judge call, tagged by run and prompt version; datasets and experiments. |
| **OpenTelemetry** | The same runs as vendor-neutral spans, with a terminal trace viewer. |

```mermaid
flowchart LR
    Q[query] --> B[BM25<br/>exact words]
    Q --> V[pgvector<br/>meaning]
    B --> F[RRF fusion]
    V --> F
    F --> RR[optional LLM rerank]
    RR --> K[top 2 runbook chunks]
```

**Full walkthrough with diagrams, state, the approval flow, retrieval stages, the database, tracing output and the model-provider notes: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).** Retrieval detail and its benchmark: [docs/retrieval.md](docs/retrieval.md).

## Run it

Requirements: Python 3.11+, and either [Ollama](https://ollama.com) or a free OpenAI-compatible API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Local model, no key:

```bash
ollama serve                    # in one terminal
ollama pull qwen2.5:14b         # about 9 GB, once
agentscope triage --interactive "checkout: 503 errors spiking since about 09:05 UTC, error rate 38%"
```

The agent investigates, prints its diagnosis, and asks `Approve rollback? [yes/no]`. Without `--interactive` it pauses and leaves the question open. Hosted models (Groq, OpenRouter, Gemini) are set in `.env`; see `.env.example`.

Eval, comparison and optional tracing:

```bash
agentscope eval --prompt v1 --run-name baseline_v1
agentscope compare baseline_v1 baseline_v2
AGENTSCOPE_OTEL=1 agentscope triage "..." && agentscope trace-view   # OpenTelemetry
agentscope experiment --name qwen25-heldout --split heldout           # LangSmith (needs a key)
pytest && ruff check . && mypy                                        # no network needed
```

## Evals

30 hand-written alerts (19 dev, 11 heldout), each with an expected category, root-cause service and rollback decision. Scores: exact match on category, root cause and rollback; trajectory checks that logs and deploys were read; and an LLM judge for whether the explanation is grounded. A judge is only trusted after `agentscope judge-check` compares it with hand labels.

A finding from the saved runs (10 cases, one run each):

| Root-cause accuracy | prompt v1 | prompt v2 |
|---|---:|---:|
| qwen2.5:14b (local) | **0.90** | 0.70 |
| ERNIE (hosted) | 0.60 | **0.90** |

The same prompt change helps one model and hurts the other, so a prompt that wins on one model is not a general improvement. Full tables and per-case notes are in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#14-eval-results-in-detail).

Retrieval benchmark (20 queries): hit@1 is 0.65 for BM25, 0.85 for vector search, 0.80 for hybrid and 0.85 for hybrid with rerank. BM25 is perfect on queries that reuse the runbook's words and weak on paraphrases.

## Limits

- **Small samples.** 10 cases per comparison, one run each, and 20 retrieval queries. Differences of one or two cases are noise.
- **Synthetic data.** Real incidents are messier and the numbers would not transfer.
- **Self-grading in the qwen runs.** The judge is the same model as the agent there, so `explanation_grounded` is the least reliable score. The ERNIE runs use a separate judge.
- **Rollback is mocked.** `mock_rollback` records the target version; no deploy system is called.
- **Checkpoints are in memory.** A paused run survives only as long as the process. Production would use a durable checkpointer.
- **Local models vary.** Temperature 0 still differs across runs and hardware, and latency depends on the laptop.

## Layout

```
src/agentscope/   graph, runner, tools, retrieval (BM25, hybrid, pgvector), evals, otel, cli
data/             logs, deploys, runbooks, eval cases (synthetic)
docs/             HOW_IT_WORKS.md, retrieval.md
results/          saved runs cited in the docs
tests/            scripted-model tests, no network
```
