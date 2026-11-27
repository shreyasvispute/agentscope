# AgentScope

An on-call triage agent for an e-commerce platform. Given an alert, it pulls logs,
deploy history and runbooks, proposes a root cause, and asks a human before it rolls
anything back. The project is mainly about the eval harness: every change to the agent
or its prompts is scored against a fixed set of alerts before it is trusted.

This is a personal project. The services, logs and runbooks are synthetic, and it
has not been run against production systems.

## What it does

```mermaid
flowchart LR
    A[Alert] --> I[investigate<br/>LLM picks tools]
    I -- tool calls --> T[tools<br/>get_logs / get_recent_deploys / search_runbooks]
    T --> I
    I -- cap reached or done --> D[diagnose<br/>structured Diagnosis]
    D -- needs_rollback = false --> R[report]
    D -- needs_rollback = true --> AP{approval<br/>human interrupt}
    AP -- no --> R
    AP -- yes --> RB[rollback<br/>previous version]
    RB --> R
```

- **Investigation** is a tool loop. The model chooses what to read. Tool calls are capped
  (`MAX_TOOL_CALLS = 8` by default), so a model that keeps asking for tools still reaches a diagnosis.
- **Diagnosis** is a pydantic schema: category, root-cause service, `needs_rollback`, evidence,
  recommended action and summary.
- **Rollback is never a tool the model can call.** It is only reachable after the approval
  interrupt, and a human answers that interrupt. The graph pauses until someone answers.
- **Runbook search** is BM25 over chunked runbooks (500 characters, 50 overlap).

## Run it

Requirements: Python 3.11+ and either [Ollama](https://ollama.com) (free, local) or any
OpenAI-compatible API with a free tier.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### Option A: local model with Ollama (no key, no cloud)

```bash
ollama serve                    # in one terminal
ollama pull qwen2.5:14b         # about 9 GB, once
agentscope triage "checkout: 503 errors spiking since about 09:05 UTC, error rate 38%"
```

### Option B: a free hosted model

Set these in `.env` (Groq shown; OpenRouter and Gemini also speak the OpenAI API):

```bash
AGENTSCOPE_PROVIDER=openai_compat
AGENTSCOPE_MODEL=llama-3.3-70b-versatile
AGENTSCOPE_BASE_URL=https://api.groq.com/openai/v1
AGENTSCOPE_API_KEY=...
```

### Run the eval

```bash
agentscope eval --prompt v1 --run-name baseline_v1
agentscope eval --prompt v2 --run-name baseline_v2
```

Each run writes `results/<run-name>.json` with per-case rows, scores, latency and a summary.
`--no-judge` skips the LLM-as-judge score, which is the slowest part.

Compare saved runs side by side. The first run is the baseline, and any case that scores lower
than it is listed:

```bash
agentscope compare baseline_v1 baseline_v2
```

### Tracing with LangSmith (optional)

Set the variables in `.env.example` and every triage run and judge call is traced. Nothing
changes when they are unset.

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=agentscope
```

What you get, and how to find it:

- **Each node and tool call** (investigate, tools, diagnose, approval, report) with inputs,
  outputs, tokens and latency. Open a run to see exactly what the model saw and why it called
  a tool.
- **Eval runs are tagged.** Triage runs carry the tags `triage`, `eval:<run-name>` and the
  prompt version, plus metadata `eval_run`, `prompt_version`, `model` and `case_index`.
  Filter with `has(tags, "eval:baseline_v2")`.
- **Judge calls are tagged the same way** (`judge`, `eval:<run-name>`, prompt version) and share
  the triage run's `thread_id`. In the Threads view a case and its verdict appear together,
  so a low `explanation_grounded` score can be traced to the exact explanation the judge read.
- **Compare models and prompts.** Tag filters let you set two eval runs side by side in the
  UI. `agentscope compare` does the same from the saved JSON without needing LangSmith.

Traces contain the alert text, tool output and model reasoning. That is fine for this synthetic
data. Do not point it at real incident data without checking what your plan retains.

### Tracing with OpenTelemetry (optional)

LangSmith is one vendor. OpenTelemetry is the open standard, so the same spans can go to Jaeger,
Grafana Tempo, Honeycomb or an OTel Collector. Set `AGENTSCOPE_OTEL=1` and every triage run and
judge call becomes a trace:

```
triage                     one alert (root span)
  investigate              graph node
    chat model             model, input/output tokens, latency
  tools
    tool get_logs          tool name, input, output size
  diagnose
  report
```

A real run (qwen2.5:14b on this laptop, `agentscope trace-view`). The two `investigate` spans are
the first model call, which asks for tools, and the second, which decides it has enough. The
model calls are where the 56 s goes; the tools take milliseconds:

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

Spans are always written to `results/otel_spans.jsonl`, and `agentscope trace-view` draws the
newest trace as a tree with durations. To also send them to a backend, set the standard
`OTEL_EXPORTER_OTLP_ENDPOINT` (for example `http://localhost:4318`). Code is in `otel.py`: one
LangChain callback handler, no changes to the graph.

### Datasets and experiments in LangSmith

```bash
agentscope dataset-upload                                   # 30 cases -> dataset agentscope-triage
agentscope experiment --name qwen25-heldout --split heldout --repeats 3
```

The first experiment (qwen2.5:14b, prompt v1, heldout split, 11 cases, one run) scored 1.00 on
category, root cause, rollback, deploys-checked and logs-checked, and 0.91 on
`explanation_grounded`. One run of 11 cases is a smoke test of the pipeline, not a ranking.

The upload is idempotent (keyed on `case_id`) and carries the dev/heldout split, so the UI can
filter by it. An experiment runs the graph on each example, scores it with the same evaluators as
`agentscope eval`, and shows the runs side by side in LangSmith.

### Tests

```bash
pytest          # graph, approval gate, tool cap, retrieval, evaluators, config: scripted model, no network
ruff check .
mypy            # strict
```

## Evals

The eval set has 30 hand-written alerts, split into dev and heldout (`data/eval_cases.json`). Each case has an expected
category, root-cause service and rollback decision.

| Score | What it checks | How |
|---|---|---|
| `category_correct` | Diagnosis category matches | exact match |
| `root_cause_correct` | Root-cause service matches | exact match |
| `rollback_correct` | Rollback decision matches. A wrong "yes" is labelled `FALSE POSITIVE` | exact match |
| `checked_deploys` | The agent looked at deploy history before deciding | trajectory check |
| `checked_logs` | The agent read logs before deciding | trajectory check |
| `explanation_grounded` | The summary and evidence support the key fact, and do not contradict it | LLM judge |

### Results: prompt v1 vs v2

Both runs used `qwen2.5:14b` through Ollama on a laptop, with the same model as the judge.
One run each, 10 cases.

| Score | v1 | v2 |
|---|---:|---:|
| category_correct | 0.80 | 0.90 |
| root_cause_correct | **0.90** | **0.70** |
| rollback_correct | 0.90 | 1.00 |
| checked_deploys | 0.90 | 1.00 |
| checked_logs | 0.90 | 1.00 |
| explanation_grounded | 0.80 | 0.80 |
| latency p50 (s) | 48.2 | 55.4 |

**v2 is not a clear win.** It improves category, rollback and the two trajectory checks, but
root-cause accuracy drops from 0.90 to 0.70. Per case:

- `notifications` (case 6): v1 correct; v2 says `dependency_outage` / `PayGate`.
- `inventory deploy v3.8` (case 9): v1 correct; v2 names `kafka-consumer-inventory-sync`.
- `search` (case 4): v1 flagged a rollback that was not needed (`FALSE POSITIVE`) with no
  tool calls. v2 investigates and gets it right.

Because there are only 10 cases and one run each, a 0.2 difference on root cause (two cases)
is not statistically meaningful. The sensible next step is the 120-case set with a held-out
split and repeated runs, not a decision on these numbers.

### Results: hosted ERNIE vs local qwen2.5

Same 10 cases. The agent is `baidu/ernie-5.5-flash-preview:free` on OpenRouter, and the judge is
`qwen2.5:14b` through Ollama, set with `AGENTSCOPE_JUDGE_*`. One run each.

| Score | qwen v1 | qwen v2 | ERNIE v1 | ERNIE v2 |
|---|---:|---:|---:|---:|
| category_correct | 0.80 | 0.90 | 0.80 | 0.90 |
| root_cause_correct | 0.90 | 0.70 | 0.60 | **0.90** |
| rollback_correct | 0.90 | 1.00 | 0.90 | 1.00 |
| checked_deploys | 0.90 | 1.00 | 1.00 | 1.00 |
| checked_logs | 0.90 | 1.00 | 1.00 | 1.00 |
| explanation_grounded | 0.80 | 0.80 | 0.90 | 1.00 |
| latency p50 (s) | 48.2 | 55.4 | 15.2 | 11.4 |

- **The prompt helps one model and hurts the other.** On ERNIE, v2 raises root-cause accuracy
  from 0.60 to 0.90. On qwen, the same change drops it from 0.90 to 0.70. A prompt that wins
  on one model is not a general improvement.
- **Latency is the hosted endpoint, not the model.** The timing covers only the triage run. The
  judge is excluded, so the gap reflects the hosted service and this laptop.
- **The judge is different from the agent for the ERNIE runs.** So `explanation_grounded` is
  less biased here than in the qwen runs, where the agent grades itself. All four columns share
  one judge, so they compare with each other.
- **Gemma 4 31B is not in this table.** It was rate-limited on OpenRouter during these runs.

One or two cases move a score by 0.1 or 0.2, so these are still single runs, not a ranking.

## Limits

- **10 cases, one run each.** Treat differences of one or two cases as noise.
- **In the qwen runs the judge is the same model as the agent** (`qwen2.5:14b`). A model grading
  its own explanations is biased, and `explanation_grounded` is the least reliable score there.
  The ERNIE runs use a separate judge.
- **Synthetic data.** The logs, deploys and runbooks are written for this project. Real
  incidents are messier and the retrieval numbers would not transfer.
- **Retrieval defaults to BM25.** Hybrid (BM25 + pgvector + rerank) is opt-in with `AGENTSCOPE_RETRIEVAL`; see `docs/retrieval.md` for how it works and what it scored.
- **Rollback is mocked.** `mock_rollback` only records the target version. No deploy system is called.
- **No single-run determinism guarantee.** Local models at temperature 0 still vary across runs
  and hardware. The latency numbers depend on this laptop.

## Layout

```
src/agentscope/
  graph.py        LangGraph state machine, approval interrupt, tool cap
  prompts.py      versioned prompts (v1, v2)
  tools.py        get_logs, get_recent_deploys, search_runbooks
  retrieval.py    BM25 over runbook chunks
  hybrid.py       BM25 + vector + rank fusion + optional rerank, with per-stage ranks
  pgstore.py      pgvector table of runbook embeddings
  embeddings.py   Ollama embedder
  experiments.py  LangSmith datasets and experiments
  otel.py         OpenTelemetry spans and `trace-view`
  variance.py     spread across repeated runs
  judge_check.py  judge vs hand labels (agreement, kappa)
  evaluators.py   code evaluators and the LLM judge
  compare.py      side-by-side comparison of saved eval runs
  evals.py        runs the eval set and writes results/
  runner.py       runs one alert, handles the pause and resume
  llm.py          provider-agnostic chat model (ollama, openai_compat)
  config.py       env-driven model config
data/             logs, deploys, runbooks, eval cases (synthetic)
tests/            scripted-model tests, no network
```

## Next

- Record repeated runs of the 30-case set (dev and heldout) per model
- Judge check with a hosted judge once the OpenRouter quota allows
- Send spans to a real OTel backend and add dashboards
