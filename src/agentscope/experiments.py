"""LangSmith datasets and experiments.

`upload_dataset` copies data/eval_cases.json into a LangSmith dataset, one example per case, with
the dev/heldout split attached so the UI can filter on it. It is idempotent: cases already
uploaded (matched by case_id) are skipped, so re-running never duplicates.

`run_experiment` runs the same graph and the same evaluators as `agentscope eval`, but through
`langsmith.evaluate`, so every run is stored as an experiment: per-case traces, per-evaluator
scores, and side-by-side comparison between experiments in the UI. results/*.json stays as the
local, offline record; LangSmith is where you browse and diff.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langsmith import Client, evaluate

from agentscope.evaluators import CODE_EVALUATORS, EvalScore, eval_tags, make_explanation_judge
from agentscope.graph import build_graph
from agentscope.runner import RunResult, run_alert

DEFAULT_DATASET = "agentscope-triage"


def to_example(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "inputs": case["inputs"],
        "outputs": case["outputs"],
        "metadata": {"case_id": case["id"], "split": case["split"]},
        "split": case["split"],
    }


def upload_dataset(
    client: Client, cases: list[dict[str, Any]], name: str = DEFAULT_DATASET
) -> dict[str, int]:
    """Create the dataset if needed and add cases it does not have yet."""
    if client.has_dataset(dataset_name=name):
        have = {
            (ex.metadata or {}).get("case_id") for ex in client.list_examples(dataset_name=name)
        }
    else:
        client.create_dataset(
            name,
            description="AgentScope on-call triage cases. Splits: dev (tune) / heldout (report).",
        )
        have = set()
    new = [to_example(c) for c in cases if c["id"] not in have]
    if new:
        client.create_examples(dataset_name=name, examples=new)
    return {"uploaded": len(new), "already_there": len(cases) - len(new)}


def as_run_result(outputs: dict[str, Any]) -> RunResult:
    """Rebuild the RunResult the evaluators expect from what the experiment target returned."""
    return RunResult(
        alert=str(outputs.get("alert", "")),
        thread_id=str(outputs.get("thread_id", "")),
        diagnosis=outputs.get("diagnosis"),
        tools_called=list(outputs.get("tools_called", [])),
        messages=[],
        interrupted=False,
        approved=None,
        result=None,
    )


def wrap_evaluator(
    fn: Callable[[RunResult, dict[str, Any]], EvalScore],
) -> Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]:
    """Adapt one of our evaluators to LangSmith's (outputs, reference_outputs) -> feedback."""

    def evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
        s = fn(as_run_result(outputs), reference_outputs)
        return {"key": s.key, "score": s.score, "comment": s.comment}

    evaluator.__name__ = getattr(fn, "__name__", "evaluator")
    return evaluator


def run_experiment(
    client: Client,
    *,
    llm: BaseChatModel,
    judge_llm: BaseChatModel,
    prompt_version: str,
    experiment_prefix: str,
    dataset_name: str = DEFAULT_DATASET,
    split: str | None = None,
    repetitions: int = 1,
    judge: bool = True,
    model_label: str = "",
    judge_label: str = "",
    structured_method: str | None = None,
    judge_structured_method: str | None = None,
) -> Any:
    app = build_graph(llm, prompt_version=prompt_version, structured_method=structured_method)
    tags = eval_tags(experiment_prefix, prompt_version)

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        out = run_alert(
            app,
            inputs["alert"],
            tags=tags,
            metadata={
                "eval_run": experiment_prefix,
                "prompt_version": prompt_version,
                "model": model_label,
            },
        )
        return {
            "alert": out.alert,
            "thread_id": out.thread_id,
            "diagnosis": out.diagnosis,
            "tools_called": out.tools_called,
        }

    evaluators = [wrap_evaluator(e) for e in CODE_EVALUATORS]
    if judge:
        judge_fn = make_explanation_judge(
            judge_llm,
            run_name=experiment_prefix,
            prompt_version=prompt_version,
            structured_method=judge_structured_method,
        )
        evaluators.append(wrap_evaluator(judge_fn))

    data = client.list_examples(dataset_name=dataset_name, splits=[split] if split else None)
    return evaluate(
        target,
        data=data,
        evaluators=evaluators,
        experiment_prefix=experiment_prefix,
        num_repetitions=repetitions,
        max_concurrency=0,  # one case at a time: local models and free tiers do not parallelise
        client=client,
        metadata={
            "model": model_label,
            "judge": judge_label if judge else None,
            "prompt_version": prompt_version,
            "split": split or "all",
        },
    )
