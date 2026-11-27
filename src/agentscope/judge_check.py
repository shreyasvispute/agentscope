"""Is the LLM judge any good? Compare it with labels a human wrote.

data/judge_labels.json holds 30 explanations (half good, half deliberately wrong) with a
hand-written grounded true/false. The judge grades the same explanations and we report raw
agreement, Cohen's kappa (agreement beyond chance) and every disagreement. A judge you have not
checked this way is an unmeasured part of your eval.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from agentscope.config import DATA_DIR
from agentscope.data import _load_json, load_eval_cases
from agentscope.evaluators import make_explanation_judge
from agentscope.runner import RunResult


def load_labels() -> list[dict[str, Any]]:
    data = _load_json(DATA_DIR / "judge_labels.json")
    if not isinstance(data, list):
        raise ValueError("judge_labels.json must be a JSON list")
    return data


def cohens_kappa(human: list[bool], judge: list[bool]) -> float:
    """Agreement corrected for chance. 1 = perfect, 0 = no better than guessing."""
    n = len(human)
    if n == 0 or n != len(judge):
        raise ValueError("need two label lists of the same non-zero length")
    observed = sum(h == j for h, j in zip(human, judge, strict=True)) / n
    p_h, p_j = sum(human) / n, sum(judge) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    human = [bool(r["human"]) for r in rows]
    judge = [bool(r["judge"]) for r in rows]
    n = len(rows)
    return {
        "n": n,
        "agreement": round(sum(h == j for h, j in zip(human, judge, strict=True)) / n, 3),
        "kappa": round(cohens_kappa(human, judge), 3),
        "false_accepts": sum(j and not h for h, j in zip(human, judge, strict=True)),
        "false_rejects": sum(h and not j for h, j in zip(human, judge, strict=True)),
        "disagreements": [r for r in rows if r["human"] != r["judge"]],
    }


def run_check(
    judge_llm: BaseChatModel,
    *,
    structured_method: str | None = None,
    sleep_s: float = 0.0,
    limit: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Grade every labelled explanation. sleep_s spaces the calls out for rate-limited hosts."""
    key_facts = {str(c["id"]): c["outputs"]["key_fact"] for c in load_eval_cases()}  # type: ignore[index]
    labels = load_labels()
    if limit:
        labels = labels[:limit]
    judge = make_explanation_judge(
        judge_llm, run_name="judge_check", structured_method=structured_method
    )
    rows: list[dict[str, Any]] = []
    for i, lab in enumerate(labels):
        fake = RunResult(
            alert=lab["case_id"],
            thread_id=f"judge-check-{i}",
            diagnosis={"summary": lab["summary"], "evidence": lab["evidence"]},
            tools_called=[],
            messages=[],
            interrupted=False,
            approved=None,
            result=None,
        )
        score = judge(fake, {"key_fact": key_facts[lab["case_id"]]})
        rows.append(
            {
                "case_id": lab["case_id"],
                "human": lab["grounded"],
                "judge": score.score >= 0.5,
                "human_why": lab["why"],
                "judge_why": score.comment,
            }
        )
        if progress:
            progress(f"[{i + 1}/{len(labels)}] {lab['case_id']}")
        if sleep_s and i < len(labels) - 1:
            time.sleep(sleep_s)
    return {**summarise(rows), "rows": rows}
