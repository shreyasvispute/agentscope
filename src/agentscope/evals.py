"""Run an eval set through the graph and score every case.

Writes results/<run_name>.json. Each row is one case with every evaluator's score, so a
regression can be traced to the case that caused it.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from agentscope.evaluators import CODE_EVALUATORS, EvalScore, eval_tags, make_explanation_judge
from agentscope.graph import build_graph
from agentscope.runner import RunResult, run_alert


def run_eval(
    cases: list[dict[str, Any]],
    *,
    llm: BaseChatModel,
    judge_llm: BaseChatModel,
    prompt_version: str,
    run_name: str,
    results_dir: Path,
    judge: bool = True,
    progress: Callable[[str], None] | None = None,
    model_label: str = "",
    judge_label: str = "",
    structured_method: str | None = None,
    judge_structured_method: str | None = None,
) -> dict[str, Any]:
    app = build_graph(llm, prompt_version=prompt_version, structured_method=structured_method)
    judge_fn = (
        make_explanation_judge(
            judge_llm,
            run_name=run_name,
            prompt_version=prompt_version,
            structured_method=judge_structured_method,
        )
        if judge
        else None
    )
    tags = eval_tags(run_name, prompt_version)
    evaluators: list[Callable[[RunResult, dict[str, Any]], EvalScore]] = list(CODE_EVALUATORS)
    if judge_fn is not None:
        evaluators.append(judge_fn)

    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases):
        inputs = case["inputs"]
        ref = case["outputs"]
        started = time.perf_counter()
        out = run_alert(
            app,
            inputs["alert"],
            tags=tags,
            metadata={
                "eval_run": run_name,
                "prompt_version": prompt_version,
                "model": model_label,
                "case_index": i,
            },
        )
        latency = time.perf_counter() - started
        scores = [asdict(ev(out, ref)) for ev in evaluators]
        rows.append(
            {
                "index": i,
                "alert": inputs["alert"],
                "expected": ref,
                "got": out.diagnosis,
                "tools_called": out.tools_called,
                "latency_s": round(latency, 3),
                "scores": scores,
            }
        )
        if progress:
            progress(f"[{i + 1}/{len(cases)}] {inputs['alert'][:60]}")

    summary = _summarise(rows)
    report = {
        "run_name": run_name,
        "prompt_version": prompt_version,
        "model": model_label,
        "judge": judge_label if judge else None,
        "summary": summary,
        "rows": rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{run_name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[str, list[float]] = {}
    for row in rows:
        for s in row["scores"]:
            by_key.setdefault(s["key"], []).append(float(s["score"]))
    latencies = [float(r["latency_s"]) for r in rows]
    summary: dict[str, Any] = {k: round(statistics.fmean(v), 3) for k, v in by_key.items()}
    summary["n"] = len(rows)
    summary["latency_p50_s"] = round(statistics.median(latencies), 3) if latencies else 0.0
    return summary
