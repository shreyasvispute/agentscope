# How AgentScope works inside

This is the deep dive behind the [README](../README.md). It follows one alert from the command line to a rollback, and shows where each piece (LangGraph, LangChain, structured output, retrieval, LangSmith, OpenTelemetry) is used.

Contents

1. [The idea in one paragraph](#1-the-idea-in-one-paragraph)
2. [One alert, end to end](#2-one-alert-end-to-end)
3. [LangGraph: the control flow](#3-langgraph-the-control-flow)
4. [LangChain: the model and tool plumbing](#4-langchain-the-model-and-tool-plumbing)
5. [Structured output vs tool calling](#5-structured-output-vs-tool-calling)
6. [The human approval gate](#6-the-human-approval-gate)
7. [RAG: how runbook search works](#7-rag-how-runbook-search-works)
8. [The database](#8-the-database)
9. [Evals](#9-evals)
10. [LangSmith: what you get](#10-langsmith-what-you-get)
11. [OpenTelemetry: what you get](#11-opentelemetry-what-you-get)
12. [Model providers and what failed](#12-model-providers-and-what-failed)
13. [Module map](#13-module-map)
14. [Eval results in detail](#14-eval-results-in-detail)

---

## 1. The idea in one paragraph

An alert comes in ("checkout: 503 errors spiking"). The agent reads logs, deploy history and runbooks, decides what is broken, and, if a rollback looks right, **stops and asks a human**. The model never has a rollback tool. The code that rolls back is only reachable through an approval step that a person answers. Around that sits an eval harness: 30 labelled alerts, scored by exact-match checks, trajectory checks and an LLM judge, so a prompt or model change is measured before it is trusted.

## 2. One alert, end to end

```mermaid
sequenceDiagram
    autonumber
    participant U as On-call (CLI)
    participant R as runner.run_alert
    participant G as LangGraph app
    participant M as Chat model
    participant T as Tools
    U->>R: agentscope triage "checkout: 503 ..."
    R->>G: invoke(initial_state, thread_id)
    loop investigate <-> tools (max 8 tool calls)
        G->>M: messages + tool schemas (bind_tools)
        M-->>G: tool_calls [get_logs, get_recent_deploys, search_runbooks]
        G->>T: ToolNode runs them
        T-->>G: ToolMessages (logs, deploys, runbook excerpts)
    end
    G->>M: transcript + Diagnosis schema (structured output)
    M-->>G: Diagnosis {category, root_cause_service, needs_rollback, evidence, ...}
    alt needs_rollback = true
        G-->>R: INTERRUPT {question, evidence}
        R->>U: "Roll back checkout? [yes/no]"
        U->>R: yes
        R->>G: Command(resume="yes") on the same thread_id
        G->>G: rollback node -> previous version
    else needs_rollback = false
        G->>G: report node
    end
    G-->>R: final state
    R-->>U: diagnosis, tools called, result
```

A real run on the local `qwen2.5:14b` model chose all three tools, diagnosed `deploy_regression` in `checkout` (the v2.14 deploy cut `DB_POOL_SIZE` from 50 to 5), paused for approval, and after a "yes" ended with `ROLLED BACK checkout to v2.13`.

## 3. LangGraph: the control flow

LangGraph is the state machine. `graph.py` defines `StateGraph(TriageState)` with six nodes and conditional edges.

```mermaid
flowchart TD
    S([START]) --> I[investigate<br/>model call with tools bound]
    I -->|asked for tools and under the cap| T[tools<br/>ToolNode]
    T --> I
    I -->|no tool calls, or cap reached| D[diagnose<br/>structured output]
    D -->|needs_rollback = true| A{{approval<br/>interrupt}}
    D -->|needs_rollback = false| P[report]
    A -->|approved| RB[rollback]
    A -->|rejected| P
    RB --> E([END])
    P --> E
```

| Node | What it does |
|---|---|
| `investigate` | Calls the model with the three tools bound. Adds the number of requested tool calls to `tool_calls_made`. |
| `tools` | LangGraph's prebuilt `ToolNode` runs whatever the model asked for and returns `ToolMessage`s. |
| `diagnose` | Flattens the conversation into plain text, then makes one structured-output call that returns a `Diagnosis`. |
| `approval` | Calls `interrupt(...)`. The graph stops here until a human answers. |
| `rollback` | Looks up the previous version and calls `mock_rollback`. Only reachable from `approval`. |
| `report` | Writes the one-line result for the no-rollback and rejected paths. |

State (`TriageState`) extends LangGraph's `MessagesState` with `alert`, `tool_calls_made`, `diagnosis`, `approved` and `result`.

**Why a graph and not a loop:**

- **A hard cap.** `route_after_investigate` sends the run to `diagnose` once `tool_calls_made` passes `MAX_TOOL_CALLS = 8`, so a model that keeps asking for tools still produces a diagnosis.
- **A pause that survives.** `interrupt()` plus a checkpointer (`InMemorySaver`) saves the state, so the run can resume later on the same `thread_id`.
- **A structural safety guarantee.** There is no edge from the model to `rollback`. Only `approval` leads there.

## 4. LangChain: the model and tool plumbing

LangChain supplies the parts the graph calls. LangGraph decides the order; LangChain does the work inside each step.

| Piece | Where | Purpose |
|---|---|---|
| `init_chat_model` | `llm.py` | One factory for `ollama` and `openai_compat`, so the graph never knows which provider it has. |
| `@tool` + `bind_tools` | `tools.py`, `graph.py` | Turns three Python functions into tool schemas the model can call. The docstrings are the model-facing descriptions. |
| `with_structured_output` | `llm.py` (`structured()`) | Forces the final answer into the `Diagnosis` schema. |
| Message types | `graph.py` | `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage` form the conversation. |
| `RecursiveCharacterTextSplitter` | `data.py` | Splits runbooks into 500-character chunks with 50 overlap. |
| `OllamaEmbeddings` | `embeddings.py` | Embeds chunks and queries for vector search. |
| Callbacks / `RunnableConfig` | `runner.py`, `otel.py` | Carries `thread_id`, tags, metadata and the OpenTelemetry handler into every call. |

The three tools:

| Tool | Returns |
|---|---|
| `get_logs(service)` | Recent log lines for one service. |
| `get_recent_deploys(service)` | Deploys with version, previous version, time and change. |
| `search_runbooks(query)` | The top 2 runbook chunks (see [RAG](#7-rag-how-runbook-search-works)). |

## 5. Structured output vs tool calling

The agent uses the model in two different ways, and they fail differently.

```mermaid
flowchart LR
    subgraph Investigate["investigate: tool calling"]
        direction TB
        A1[messages + 3 tool schemas] --> A2[model]
        A2 --> A3["AIMessage.tool_calls<br/>[{name, args}]"]
    end
    subgraph Diagnose["diagnose: structured output"]
        direction TB
        B1[transcript as plain text] --> B2[model]
        B2 --> B3["Diagnosis (pydantic)<br/>category, root_cause_service,<br/>needs_rollback, evidence,<br/>recommended_action, summary"]
    end
    Investigate --> Diagnose
```

- **Tool calling** lets the model decide what to read next. The output is a list of calls, and the graph executes them.
- **Structured output** forces one answer into a fixed shape. `Diagnosis.category` is a closed set (`deploy_regression`, `dependency_outage`, `config_expiry`, `resource_exhaustion`, `data_pipeline_lag`, `no_issue`), so the router and the evals can rely on it.
- The two are separate calls on purpose. The tool loop can wander; the final answer cannot.
- `AGENTSCOPE_STRUCTURED_METHOD=function_calling` switches the structured call to tool-style output for models that cannot do native JSON-schema output (qwen3.5 on Ollama is one).

## 6. The human approval gate

```mermaid
stateDiagram-v2
    [*] --> Investigating
    Investigating --> Diagnosed
    Diagnosed --> Report: needs_rollback = false
    Diagnosed --> Paused: needs_rollback = true
    Paused --> RolledBack: Command(resume="yes")
    Paused --> Report: any other answer
    RolledBack --> [*]
    Report --> [*]
```

- `approval` calls `interrupt({"question": ..., "evidence": [...]})`. The checkpointer stores the state under the `thread_id`.
- `runner.run_alert` checks `app.get_state(config)` for pending interrupts. If a `decide` callback was given, it passes the answer back with `Command(resume=answer)` on the same thread.
- Only "yes", "y" and "true" count as approval. Anything else goes to `report` and nothing changes.
- **The eval never rolls anything back.** With `decide=None` a pause is left open and recorded in `pending_question`; the eval grades the diagnosis only.
- `mock_rollback` records the target version. No deploy system is called.

## 7. RAG: how runbook search works

Retrieval-augmented generation here means: before the model answers, look up the most relevant runbook text and put it in front of the model. The model does not memorise the runbooks; it reads the right paragraph at the moment it needs it.

**Indexing (done once):**

```mermaid
flowchart LR
    MD[10 runbook .md files] --> SP["split: 500 chars, 50 overlap"]
    SP --> CH[chunks]
    CH --> BM[BM25 index<br/>in memory]
    CH --> EM["embed with nomic-embed-text<br/>768 numbers per chunk"]
    EM --> PG[("Postgres + pgvector<br/>table runbook_chunks")]
```

**Searching (every `search_runbooks` call):**

```mermaid
flowchart TD
    Q[query from the model] --> B[BM25<br/>exact words]
    Q --> V[vector search<br/>meaning]
    B -->|ranked list A| F[Reciprocal Rank Fusion<br/>score = sum of 1 / 60 + rank]
    V -->|ranked list B| F
    F --> RR{rerank on?}
    RR -->|hybrid+rerank| L[LLM reorders top 6]
    RR -->|hybrid| K[top 2 chunks]
    L --> K
    K --> TOOL[returned to the agent as the tool result]
```

| Mode (`AGENTSCOPE_RETRIEVAL`) | What runs | Needs |
|---|---|---|
| `bm25` (default) | Keyword search only | nothing, works offline |
| `hybrid` | BM25 + pgvector, merged by RRF | Postgres with pgvector, Ollama `nomic-embed-text` |
| `hybrid+rerank` | The same, then a model reorders the top 6 | the above plus the chat model |

- **BM25** scores chunks by how often the query words appear, boosting rare words. Strong on exact tokens like `x509` or `OOMKilled`; blind to synonyms. The implementation is hand-written in `retrieval.py`.
- **Embeddings** map text to a vector so that similar meaning is close. "stock numbers are old" lands near the Kafka consumer-lag runbook even with no shared words.
- **RRF** merges the two ranked lists using only positions, so the two score scales never need normalising. Constant 60, candidate pool of 8 per list.
- **Rerank** shows a model the query and the 6 best candidates together and asks for an order (structured output again, schema `RerankOrder`). If it fails, the fused order is kept and a note says so.
- **Fallback.** If Postgres or the embedder is unreachable, `hybrid` falls back to BM25 and logs a warning. An investigation never fails because the database is down.

Measured on 20 labelled queries (8 reuse the runbook's words, 12 paraphrase them):

| Mode | hit@1 | hit@2 | MRR | paraphrase hit@2 |
|---|---:|---:|---:|---:|
| bm25 | 0.65 | 0.80 | 0.74 | 0.67 |
| vector | 0.85 | 0.90 | 0.90 | 0.83 |
| hybrid (RRF) | 0.80 | 0.85 | 0.86 | 0.75 |
| hybrid + rerank | 0.85 | 0.90 | 0.90 | 0.83 |

BM25 is perfect on the lexical queries and weak on paraphrases. Plain RRF did not beat vector search alone on this set, and rerank recovered the loss. Twenty queries over ten short runbooks is small, so one query (0.05) is noise. More in [retrieval.md](retrieval.md).

## 8. The database

| Store | Used for | Notes |
|---|---|---|
| **Postgres + pgvector** | Runbook embeddings | Table `runbook_chunks`, HNSW index with cosine distance. Default DSN `postgresql://agentscope@127.0.0.1:5433/agentscope`. Search is `ORDER BY embedding <=> query`. Chunks are re-embedded only when their content hash or the embedding model changes. |
| **In memory** | BM25 index, LangGraph checkpoints (`InMemorySaver`) | Rebuilt on start. A pause lives only as long as the process; production would use a durable checkpointer. |
| **JSON files** | `data/` logs, deploys, eval cases, labels | Synthetic and read-only. |

There is no database in the default path. The `bm25` mode and the whole eval run offline.

## 9. Evals

30 hand-written alerts in `data/eval_cases.json`, split into 19 dev and 11 heldout. Each case has an expected category, root-cause service and rollback decision.

| Score | Checks | Method |
|---|---|---|
| `category_correct` | Diagnosis category matches | exact match |
| `root_cause_correct` | Root-cause service matches | exact match |
| `rollback_correct` | Rollback decision matches (a wrong "yes" is labelled `FALSE POSITIVE`) | exact match |
| `checked_deploys` | The agent looked at deploy history before deciding | trajectory check |
| `checked_logs` | The agent read logs before deciding | trajectory check |
| `explanation_grounded` | Summary and evidence support the key fact and do not contradict it | LLM judge |

The trajectory checks use `tool_names_called`, which counts only tool calls that got a `ToolMessage` back. A request the step cap refused cannot satisfy a check.

Tools around the evals:

| Command | Purpose |
|---|---|
| `agentscope eval --prompt v1 --run-name X` | Run the set, write `results/X.json`. `--no-judge` skips the slow judge. |
| `agentscope compare A B` | Side by side; lists every case that scored lower than the baseline. |
| `agentscope judge-check` | Judge against hand labels (agreement and kappa), because an unchecked judge is a guess. |
| `agentscope variance` | Spread across repeated runs. |
| `agentscope retrieval-eval` | The 20-query retrieval benchmark. |
| `agentscope dataset-upload` / `experiment` | Push the cases to LangSmith and run a tracked experiment. |

## 10. LangSmith: what you get

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=agentscope`. Nothing changes when they are unset.

```mermaid
flowchart LR
    RUN[run_alert] -->|tags, metadata, thread_id| LS[(LangSmith project: agentscope)]
    JUDGE[judge call] -->|same thread_id, judge tag| LS
    EXP[agentscope experiment] -->|dataset agentscope-triage| LS
    LS --> UI1[Trace tree per alert:<br/>every node, tool call, prompt, tokens, latency]
    LS --> UI2[Threads view:<br/>case and its verdict together]
    LS --> UI3[Experiments:<br/>runs side by side by prompt or model]
```

- **Trace per alert:** each node and tool call with inputs, outputs, tokens and latency. Open one to see exactly what the model saw.
- **Tags and metadata:** triage runs carry `triage`, `eval:<run-name>` and the prompt version, plus `eval_run`, `prompt_version`, `model`, `case_index`. Filter with `has(tags, "eval:baseline_v2")`.
- **Judge calls** are tagged the same way and share the triage run's `thread_id`, so the Threads view shows a case beside its verdict.
- **Datasets and experiments:** `dataset-upload` is idempotent (keyed on `case_id`) and carries the dev/heldout split. `experiment` runs the graph on each example with the same evaluators as `agentscope eval`.

Traces contain alert text, tool output and model reasoning. That is fine for synthetic data. Check what your plan retains before pointing it at real incidents.

## 11. OpenTelemetry: what you get

LangSmith is one vendor. OpenTelemetry is the open standard, so the same data can go to Jaeger, Grafana Tempo, Honeycomb or an OTel Collector. `otel.py` is a single LangChain callback handler; the graph is unchanged.

Set `AGENTSCOPE_OTEL=1`. Spans are always written to `results/otel_spans.jsonl`, and `agentscope trace-view [--last N]` draws a trace as a tree. To send them to a backend as well, set `OTEL_EXPORTER_OTLP_ENDPOINT` (for example `http://localhost:4318`).

A real run (`qwen2.5:14b` on a laptop):

```
triage  56714.8ms
  investigate  5625.0ms
    chat model  5621.8ms  model=qwen2.5:14b tokens=387+66
  tools  6.5ms
    tool get_logs  3.8ms  in={'service': 'checkout'}
    tool get_recent_deploys  4.3ms  in={'service': 'checkout'}
    tool search_runbooks  3.3ms  in={'query': '503 errors'}
  investigate  26710.2ms
    chat model  26707.4ms  model=qwen2.5:14b tokens=970+268
  diagnose  24237.1ms
    chat model  24231.9ms  model=qwen2.5:14b tokens=903+295
  approval  0.5ms        <- paused for a human; not an error
```

What the trace shows:

- **Time is the model.** Of 56.7 s, about 56 s is the three model calls. All three tools together take about 11 ms.
- **The pause is visible.** `approval` ends in 0.5 ms because the graph stopped and waited, not because it was fast.
- **The resume is a second trace.** Answering "yes" starts a new `triage` root span on the same `thread_id`, so one alert with an approval appears as two traces.
- **Token counts per call** show how the prompt grows: 387 in on the first call, 970 after the tool results arrive.

| | LangSmith | OpenTelemetry |
|---|---|---|
| Strength | LLM-aware: prompts, tags, threads, datasets, experiments | Vendor-neutral: fits an existing observability stack |
| Needs | An account and key | Nothing locally; an endpoint if you want a backend |
| Used here for | Debugging a run, comparing eval runs, experiments | Latency breakdown, a portable trace format |

## 12. Model providers and what failed

`llm.py` is the only file that knows which providers exist.

| Provider | Config | Notes |
|---|---|---|
| `ollama` | `AGENTSCOPE_MODEL=qwen2.5:14b` | Local, free, no key. Context fixed at 8192 tokens. |
| `openai_compat` | `AGENTSCOPE_BASE_URL`, `AGENTSCOPE_API_KEY` | Any OpenAI-style endpoint (Groq, OpenRouter, Gemini). Retries with backoff (6 retries, 120 s timeout) because free tiers rate-limit. |

A separate judge model can be set with `AGENTSCOPE_JUDGE_PROVIDER` and `AGENTSCOPE_JUDGE_MODEL`, so the agent is not grading its own explanations.

**Apple Foundation Models through `fm serve` did not work for triage.** Probing the local server found:

- The pydantic JSON schema includes `title` keys, and the server returns 400 ("Named string types must have a non-empty enum field"). A schema with `title` stripped is accepted.
- The model never returned `tool_calls`, so the investigate loop cannot run.
- `tool_choice: required` returned 500.
- Diagnosis quality was weak, and first requests sometimes timed out.

Stripping `title` would fix the schema error, but the missing tool calls make the model unusable for the investigate step, so this is not implemented.

## 13. Module map

```
src/agentscope/
  graph.py         LangGraph state machine, approval interrupt, tool cap
  runner.py        runs one alert, handles pause and resume
  schema.py        the Diagnosis schema and the category set
  prompts.py       versioned prompts (v1, v2); a prompt change goes through the eval
  tools.py         get_logs, get_recent_deploys, search_runbooks
  llm.py           provider-agnostic chat model, structured() helper
  config.py        env-driven model config
  data.py          loads data/, splits runbooks into chunks
  search.py        picks bm25 / hybrid / hybrid+rerank, falls back to BM25
  retrieval.py     hand-written BM25
  hybrid.py        BM25 + vector + RRF + optional rerank, with per-stage ranks
  pgstore.py       pgvector table of runbook embeddings
  embeddings.py    Ollama embedder
  retrieval_eval.py  the 20-query retrieval benchmark
  evaluators.py    code evaluators and the LLM judge
  evals.py         runs the eval set, writes results/
  compare.py       side-by-side comparison of saved runs
  judge_check.py   judge vs hand labels
  variance.py      spread across repeated runs
  experiments.py   LangSmith datasets and experiments
  otel.py          OpenTelemetry spans and trace-view
  cli.py           the `agentscope` command
data/              logs, deploys, runbooks, eval cases, labels (synthetic)
tests/             scripted-model tests, no network
results/           the saved runs cited in the docs
```

## 14. Eval results in detail

### Prompt v1 vs v2

Both runs used `qwen2.5:14b` through Ollama, with the same model as the judge. One run each, 10 cases.

| Score | v1 | v2 |
|---|---:|---:|
| category_correct | 0.80 | 0.90 |
| root_cause_correct | **0.90** | **0.70** |
| rollback_correct | 0.90 | 1.00 |
| checked_deploys | 0.90 | 1.00 |
| checked_logs | 0.90 | 1.00 |
| explanation_grounded | 0.80 | 0.80 |
| latency p50 (s) | 48.2 | 55.4 |

v2 is not a clear win. It improves category, rollback and the two trajectory checks, but root-cause accuracy drops from 0.90 to 0.70:

- `notifications` (case 6): v1 correct; v2 says `dependency_outage` / `PayGate`.
- `inventory deploy v3.8` (case 9): v1 correct; v2 names `kafka-consumer-inventory-sync`.
- `search` (case 4): v1 flagged a rollback that was not needed (`FALSE POSITIVE`) with no tool calls. v2 investigates and gets it right.

With 10 cases and one run each, a 0.2 difference (two cases) is not statistically meaningful.

### Hosted ERNIE vs local qwen2.5

Same 10 cases. The agent is `baidu/ernie-5.5-flash-preview:free` on OpenRouter; the judge is `qwen2.5:14b` through Ollama. One run each.

| Score | qwen v1 | qwen v2 | ERNIE v1 | ERNIE v2 |
|---|---:|---:|---:|---:|
| category_correct | 0.80 | 0.90 | 0.80 | 0.90 |
| root_cause_correct | 0.90 | 0.70 | 0.60 | **0.90** |
| rollback_correct | 0.90 | 1.00 | 0.90 | 1.00 |
| checked_deploys | 0.90 | 1.00 | 1.00 | 1.00 |
| checked_logs | 0.90 | 1.00 | 1.00 | 1.00 |
| explanation_grounded | 0.80 | 0.80 | 0.90 | 1.00 |
| latency p50 (s) | 48.2 | 55.4 | 15.2 | 11.4 |

- **The prompt helps one model and hurts the other.** On ERNIE, v2 lifts root-cause accuracy from 0.60 to 0.90. On qwen, it drops it from 0.90 to 0.70. A prompt that wins on one model is not a general improvement.
- **Latency is the hosted endpoint, not the model.** Timing covers only the triage run; the judge is excluded.
- **The judge differs from the agent for the ERNIE runs**, so `explanation_grounded` is less biased there than in the qwen runs, where the agent grades itself. All four columns share one judge, so they compare with each other.
- Gemma 4 31B is not in the table: it was rate-limited on OpenRouter during these runs.

### First LangSmith experiment

qwen2.5:14b, prompt v1, heldout split, 11 cases, one run: 1.00 on category, root cause, rollback, deploys-checked and logs-checked, and 0.91 on `explanation_grounded`. One run of 11 cases is a smoke test of the pipeline, not a ranking.
