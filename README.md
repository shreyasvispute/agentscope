# AgentScope

An on-call triage agent with a human approval gate, and an eval harness that scores every change to it.

Given an alert, the agent reads logs, deploy history and runbooks, names the root cause, and, if a rollback looks right, **stops and asks a person**. The model has no rollback tool: the only path to rollback goes through an approval step that a human answers. Every prompt or model change is scored against 30 labelled alerts before it is trusted.

This is a personal project. The services, logs and runbooks are synthetic, and it has not been run against production systems.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Commands](#commands)
- [Hybrid retrieval setup (optional)](#hybrid-retrieval-setup-optional)
- [Tracing (optional)](#tracing-optional)
- [Evals and results](#evals-and-results)
- [Project structure](#project-structure)
- [Tests and checks](#tests-and-checks)
- [Limits](#limits)
- [Further reading](#further-reading)

## Features

- **Agentic investigation.** The model chooses which of three tools to call (logs, deploy history, runbook search), capped at 8 calls so it always reaches a diagnosis.
- **Structured diagnosis.** The final answer is a validated schema: category, root-cause service, `needs_rollback`, evidence, recommended action, summary.
- **Human approval gate.** Rollback is never a tool. The graph pauses at an `interrupt()` and only a person's "yes" reaches the rollback step.
- **Provider-agnostic.** Runs on a local model through Ollama, or any OpenAI-compatible API with a free tier. No cloud account needed.
- **Hybrid RAG over runbooks.** BM25 keyword search, pgvector semantic search, Reciprocal Rank Fusion and an optional LLM rerank, with automatic fallback to BM25.
- **Eval harness.** 30 labelled alerts (dev and heldout splits), exact-match and trajectory scorers, an LLM judge that is itself checked against hand labels, run comparison and variance across repeats.
- **Observability.** LangSmith traces, datasets and experiments, plus vendor-neutral OpenTelemetry spans with a terminal viewer.

Stack: Python 3.11+, LangGraph, LangChain, pydantic, Ollama, Postgres + pgvector, LangSmith, OpenTelemetry, pytest, ruff, mypy (strict).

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
| **LangGraph** | The state machine: tool loop with a hard cap, conditional routing, and `interrupt()` for the approval pause. The run resumes on the same `thread_id`. |
| **LangChain** | The model and tool plumbing: one chat-model factory for Ollama and OpenAI-compatible APIs, `@tool` definitions, `with_structured_output` for the final `Diagnosis`, text splitting and embeddings. |
| **RAG** | `search_runbooks` retrieves runbook excerpts (diagram below). |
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

The agent tools:

| Tool | Returns |
|---|---|
| `get_logs(service)` | Recent log lines for one service |
| `get_recent_deploys(service)` | Deploys with version, previous version, time and change |
| `search_runbooks(query)` | The top 2 matching runbook excerpts |

A step-by-step walkthrough with more diagrams is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Quick start

Requirements: Python 3.11 or newer, plus either [Ollama](https://ollama.com) (free, local) or an API key for any OpenAI-compatible service with a free tier.

```bash
git clone git@github.com:shreyasvispute/agentscope.git
cd agentscope
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

**Option A: local model with Ollama (no key, no cloud)**

```bash
ollama serve                    # in one terminal
ollama pull qwen2.5:14b         # about 9 GB, once
agentscope triage --interactive "checkout: 503 errors spiking since about 09:05 UTC, error rate 38%"
```

The agent investigates, prints a diagnosis, and asks `Approve rollback? [yes/no]`. Without `--interactive` it pauses at the approval step and leaves the question open. A local 14B model takes about a minute per alert on a laptop.

**Option B: a free hosted model**

Set these in `.env` (Groq shown; OpenRouter and Gemini also speak the OpenAI API):

```bash
AGENTSCOPE_PROVIDER=openai_compat
AGENTSCOPE_MODEL=llama-3.3-70b-versatile
AGENTSCOPE_BASE_URL=https://api.groq.com/openai/v1
AGENTSCOPE_API_KEY=...
```

Pick a model that supports tool calling. Free tiers rate-limit, so hosted calls retry with backoff.

## Configuration

All settings are environment variables, read from `.env` (copy `.env.example`). Everything has a default except the hosted API key.

| Variable | Default | Purpose |
|---|---|---|
| `AGENTSCOPE_PROVIDER` | `ollama` | `ollama` or `openai_compat` |
| `AGENTSCOPE_MODEL` | `qwen2.5:14b` | Model name for the agent |
| `AGENTSCOPE_BASE_URL` | none | Endpoint for `openai_compat` |
| `AGENTSCOPE_API_KEY` | none | Key for `openai_compat` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama address |
| `AGENTSCOPE_STRUCTURED_METHOD` | provider default | Set `function_calling` for models that cannot do native JSON-schema output (qwen3.5 on Ollama) |
| `AGENTSCOPE_JUDGE_PROVIDER` / `_MODEL` / `_BASE_URL` / `_API_KEY` / `_STRUCTURED_METHOD` | the agent's settings | A separate model for the LLM judge, so the agent does not grade itself |
| `AGENTSCOPE_RETRIEVAL` | `bm25` | `bm25`, `hybrid` or `hybrid+rerank` |
| `AGENTSCOPE_PG_DSN` | `postgresql://agentscope@127.0.0.1:5433/agentscope` | Postgres connection for hybrid retrieval |
| `AGENTSCOPE_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `AGENTSCOPE_OTEL` | off | `1` writes OpenTelemetry spans |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | none | Also send spans to this collector, for example `http://localhost:4318` |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | off | LangSmith tracing |
| `AGENTSCOPE_DATA_DIR` / `AGENTSCOPE_RESULTS_DIR` | `data/` and `results/` | Where data is read and results are written |

## Commands

The `agentscope` command is installed by `pip install -e .`.

| Command | What it does |
|---|---|
| `agentscope triage "<alert>" [--interactive] [--prompt v1\|v2]` | Triage one alert. `--interactive` answers the approval prompt in the terminal. |
| `agentscope eval --prompt v1 --run-name NAME [--limit N] [--no-judge]` | Run the eval set and write `results/NAME.json`. `--no-judge` skips the slow LLM judge. |
| `agentscope compare A B ...` | Side by side; the first run is the baseline and every case that scored lower is listed. |
| `agentscope variance A B ...` | Spread across repeated saved runs. |
| `agentscope judge-check` | Grade the LLM judge against hand labels (agreement and kappa). |
| `agentscope index` | Embed the runbooks into pgvector (skips if unchanged). |
| `agentscope retrieve "<query>" [--rerank] [-k N]` | Search the runbooks and show every retrieval stage with its rank. |
| `agentscope retrieval-eval [--rerank]` | BM25 vs vector vs hybrid on 20 labelled queries. |
| `agentscope dataset-upload` | Copy the 30 cases into a LangSmith dataset (idempotent). |
| `agentscope experiment --name NAME [--split dev\|heldout] [--repeats N]` | Run the eval as a LangSmith experiment. |
| `agentscope trace-view [--last N]` | Draw the newest OpenTelemetry traces as a tree. |

## Hybrid retrieval setup (optional)

The default `bm25` mode needs nothing and works offline. Hybrid retrieval adds semantic search and needs Postgres with the `pgvector` extension, plus an embedding model in Ollama.

```bash
ollama pull nomic-embed-text

# Any Postgres with pgvector works; this is one way to get one on port 5433.
docker run -d --name agentscope-pg -p 5433:5432 \
  -e POSTGRES_USER=agentscope -e POSTGRES_DB=agentscope \
  -e POSTGRES_HOST_AUTH_METHOD=trust \
  pgvector/pgvector:pg16
```

Then set `AGENTSCOPE_RETRIEVAL=hybrid` (or `hybrid+rerank`) in `.env`, and:

```bash
agentscope index                                                 # embed the runbooks once
agentscope retrieve "inventory numbers on the site are old" --rerank
agentscope retrieval-eval --rerank
```

If Postgres or the embedder is down, search falls back to BM25 and logs a warning, so an investigation never fails because of the database. Details and the benchmark are in [docs/retrieval.md](docs/retrieval.md).

## Tracing (optional)

**LangSmith** (hosted, LLM-aware). Set in `.env`:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=agentscope
```

Every node, tool call and judge call is traced with inputs, outputs, tokens and latency. Eval runs carry the tags `triage`, `eval:<run-name>` and the prompt version, so two runs can be compared in the UI. Nothing changes when the variables are unset. Traces contain alert text and model output, so check what your plan retains before using real incident data.

**OpenTelemetry** (open standard). Set `AGENTSCOPE_OTEL=1`, run a triage, then `agentscope trace-view`:

```
triage  56714.8ms
  investigate  5625.0ms
    chat model  5621.8ms  model=qwen2.5:14b tokens=387+66
  tools  6.5ms
    tool get_logs  3.8ms  in={'service': 'checkout'}
    tool get_recent_deploys  4.3ms  in={'service': 'checkout'}
    tool search_runbooks  3.3ms  in={'query': '503 errors'}
  investigate  26710.2ms
  diagnose  24237.1ms
  approval  0.5ms        <- paused for a human; not an error
```

Spans are written to `results/otel_spans.jsonl`. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to also send them to Jaeger, Tempo, Honeycomb or an OTel Collector.

## Evals and results

30 hand-written alerts in `data/eval_cases.json` (19 dev, 11 heldout), each with an expected category, root-cause service and rollback decision.

| Score | What it checks | How |
|---|---|---|
| `category_correct` | Diagnosis category matches | exact match |
| `root_cause_correct` | Root-cause service matches | exact match |
| `rollback_correct` | Rollback decision matches; a wrong "yes" is labelled `FALSE POSITIVE` | exact match |
| `checked_deploys` / `checked_logs` | The agent read deploys and logs before deciding | trajectory check |
| `explanation_grounded` | Summary and evidence support the key fact | LLM judge |

Saved runs (10 cases, one run each):

| Root-cause accuracy | prompt v1 | prompt v2 |
|---|---:|---:|
| qwen2.5:14b (local) | **0.90** | 0.70 |
| ERNIE (hosted) | 0.60 | **0.90** |

The same prompt change helps one model and hurts the other, so a prompt that wins on one model is not a general improvement. Retrieval benchmark (20 queries, hit@1): BM25 0.65, vector 0.85, hybrid 0.80, hybrid with rerank 0.85. Full tables and per-case notes: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#14-eval-results-in-detail).

## Project structure

```
agentscope/
├── README.md
├── pyproject.toml            dependencies, the `agentscope` command, pytest/mypy config
├── .env.example              every setting, documented
├── src/agentscope/
│   ├── cli.py                the `agentscope` command and its subcommands
│   ├── graph.py              LangGraph state machine, approval interrupt, tool cap
│   ├── runner.py             runs one alert, handles pause and resume
│   ├── schema.py             the Diagnosis schema and category set
│   ├── prompts.py            versioned prompts (v1, v2)
│   ├── tools.py              get_logs, get_recent_deploys, search_runbooks
│   ├── llm.py                chat-model factory (ollama, openai_compat), structured output
│   ├── config.py             environment-driven model config
│   ├── data.py               loads data/, splits runbooks into chunks
│   ├── search.py             picks bm25 / hybrid / hybrid+rerank, with fallback
│   ├── retrieval.py          BM25
│   ├── hybrid.py             BM25 + vector + RRF + optional rerank
│   ├── pgstore.py            pgvector table of runbook embeddings
│   ├── embeddings.py         Ollama embedder
│   ├── retrieval_eval.py     the 20-query retrieval benchmark
│   ├── evaluators.py         exact-match and trajectory scorers, LLM judge
│   ├── evals.py              runs the eval set, writes results/
│   ├── compare.py            side-by-side comparison of saved runs
│   ├── judge_check.py        judge vs hand labels
│   ├── variance.py           spread across repeated runs
│   ├── experiments.py        LangSmith datasets and experiments
│   └── otel.py               OpenTelemetry spans and trace-view
├── data/                     all synthetic
│   ├── logs.json             recent log lines per service
│   ├── deploys.json          deploy history per service
│   ├── runbooks/             10 markdown runbooks
│   ├── eval_cases.json       30 labelled alerts (dev / heldout)
│   ├── judge_labels.json     hand labels for checking the judge
│   └── retrieval_queries.json  20 labelled retrieval queries
├── docs/
│   ├── HOW_IT_WORKS.md       inner workings, diagrams and full results
│   └── retrieval.md          retrieval pipeline and benchmark
├── results/                  saved runs cited in the docs; other outputs are git-ignored
└── tests/                    scripted-model tests, no network
```

## Tests and checks

```bash
pytest          # graph, approval gate, tool cap, retrieval, evaluators, config, tracing
ruff check .
mypy            # strict
```

The tests use a scripted fake model, so they need no network, Ollama or Postgres.

## Limits

- **Small samples.** 10 cases per comparison, one run each, and 20 retrieval queries. Differences of one or two cases are noise.
- **Synthetic data.** Real incidents are messier and the numbers would not transfer.
- **Self-grading in the qwen runs.** The judge is the same model as the agent there, so `explanation_grounded` is the least reliable score. The ERNIE runs use a separate judge.
- **Rollback is mocked.** `mock_rollback` records the target version; no deploy system is called.
- **Checkpoints are in memory.** A paused run survives only as long as the process. Production would use a durable checkpointer.
- **Local models vary.** Temperature 0 still differs across runs and hardware, and latency depends on the laptop.
- **Apple Foundation Models (`fm serve`) do not work** as the agent model: no tool calls, and the schema is rejected. See [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#12-model-providers-and-what-failed).

## Further reading

- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): end-to-end flow, LangGraph, LangChain, structured output, approval gate, RAG, database, evals, LangSmith, OpenTelemetry
- [docs/retrieval.md](docs/retrieval.md): how runbook retrieval works and what it scored
