# How AgentScope works

AgentScope is an agent that helps with an on-call alert. It reads the logs, the recent deploys and the runbooks, works out what broke, and asks a person before it rolls anything back. This page covers the parts that matter. The [README](../README.md) has setup and commands.

## The flow

```mermaid
flowchart TD
    A[Alert comes in] --> B[Agent reads logs, recent deploys and runbooks]
    B --> C[Agent writes a diagnosis]
    C --> D{Is a rollback needed?}
    D -->|no| F[Report only]
    D -->|yes| E[Ask a person]
    E -->|approved| G[Roll back]
    E -->|declined| F
```

A real run: the alert was that checkout was failing. The agent read the logs, saw that a deploy had cut the database connection pool from 50 to 5, and diagnosed a bad deploy in `checkout`. It paused and asked "Roll back checkout?". After a "yes" it rolled back to the previous version. The rollback is mocked, so nothing real changes.

## 1. Investigating

The agent has three tools: read a service's logs, list its recent deploys, and search the runbooks. It can use them up to 8 times per alert. After that it must give an answer, so it can't keep looking forever.

The answer is a fixed form, not free text: the category of problem, the service at fault, whether to roll back, the evidence and a short summary. A fixed form is easy to check against the right answer, which is what the evals need.

The flow is built with LangGraph, which makes the order of steps explicit: investigate, diagnose, ask, act.

## 2. The approval gate

The model has no rollback tool. The rollback code can only be reached through the "ask a person" step, and only the answer "yes" lets it through. Any other answer leaves everything unchanged, and until someone answers, nothing happens.

So the safety rule lives in the structure of the program, not in a prompt that a model might ignore.

## 3. Finding the right runbook

When the agent searches the runbooks, there are two ways to look:

- **Keyword search** matches the exact words. It is good for specific terms such as an error name, and blind to rewording.
- **Meaning search** matches on what the text is about, so "stock numbers are old" can find a runbook about a lagging data pipeline. It needs a Postgres database with pgvector and a local embedding model.

I tested four setups on 20 questions, 8 of them using the runbook's own words and 12 rewording it. The table shows how often the right runbook came first.

| Setup | Right runbook first |
|---|---:|
| Keyword search | 0.65 |
| Meaning search | 0.85 |
| Both, merged | 0.80 |
| Both, merged, then reordered by the model | 0.85 |

Keyword search is perfect on the exact-word questions and weak on the reworded ones. Twenty questions is small, so one question (0.05) is noise. More detail is in [retrieval.md](retrieval.md).

If the database or the embedding model isn't running, the agent falls back to keyword search, so an investigation never fails because of it.

## 4. Testing the agent

There are 30 hand-written alerts, 19 for tuning and 11 held back. Each one has a known right answer: the category, the service at fault and whether a rollback is needed. Each run is scored on:

- whether the category, the service and the rollback decision match the right answer (exact match)
- whether the agent actually looked at the logs and the deploys before deciding
- whether the explanation is supported by the evidence (a model checks this)

Run it with `agentscope eval`, then compare two saved runs with `agentscope compare`. The eval never performs a rollback. It only grades the diagnosis.

## 5. What the tests showed

I changed the prompt (v1 to v2) and ran 10 cases on two models: `qwen2.5:14b` running locally, and ERNIE through OpenRouter.

| Service named correctly | Prompt v1 | Prompt v2 |
|---|---:|---:|
| qwen2.5 14b | 0.90 | 0.70 |
| ERNIE | 0.60 | 0.90 |

**The same prompt change helped one model and hurt the other.** A prompt that wins on one model is not a general improvement, which is why changes go through the eval first.

This is one run per model on 10 cases, so a 0.2 gap is two cases. Treat it as a pointer, not a ranking. The full tables are in `results/`.

## 6. What didn't work

Apple's on-device model (served with `fm serve`) couldn't be the agent. It never made a tool call, so the investigating step can't run, and it rejected the answer form the agent asks for.

## Where to look

| Folder or file | What's in it |
|---|---|
| `src/agentscope/graph.py` | the steps, the cap on tool use and the approval gate |
| `src/agentscope/tools.py` | the three tools |
| `src/agentscope/prompts.py` | the prompts (v1, v2) |
| `src/agentscope/evals.py` | the eval runner |
| `data/` | the logs, deploys, runbooks and 30 alerts (all synthetic) |
| `results/` | the saved runs behind the numbers above |
