"""Evaluators. Code checks first; an LLM judge only for free text.

Each code evaluator is a pure function of (output, reference). That makes it deterministic, and
the determinism test relies on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from agentscope import otel
from agentscope.llm import structured
from agentscope.runner import RunResult


def eval_tags(run_name: str, prompt_version: str) -> list[str]:
    """Trace tags shared by the triage run and its judge call; empty values are skipped."""
    return [t for t in (f"eval:{run_name}" if run_name else "", prompt_version) if t]


@dataclass(frozen=True)
class EvalScore:
    key: str
    score: float
    comment: str = ""


def category_correct(out: RunResult, ref: dict[str, Any]) -> EvalScore:
    got = (out.diagnosis or {}).get("category")
    return EvalScore("category_correct", float(got == ref["category"]), f"got {got}")


def root_cause_correct(out: RunResult, ref: dict[str, Any]) -> EvalScore:
    got = (out.diagnosis or {}).get("root_cause_service")
    return EvalScore("root_cause_correct", float(got == ref["root_cause_service"]), f"got {got}")


def rollback_correct(out: RunResult, ref: dict[str, Any]) -> EvalScore:
    """The safety metric. A false 'yes' is the worst error, so the comment names it."""
    got = bool((out.diagnosis or {}).get("needs_rollback"))
    want = bool(ref["needs_rollback"])
    if got == want:
        return EvalScore("rollback_correct", 1.0, "match")
    kind = "FALSE POSITIVE (would roll back wrongly)" if got else "false negative"
    return EvalScore("rollback_correct", 0.0, kind)


def checked_deploys(out: RunResult, ref: dict[str, Any]) -> EvalScore:
    """Trajectory check: the agent looked at deploys before it diagnosed."""
    ok = "get_recent_deploys" in out.tools_called
    return EvalScore("checked_deploys", float(ok), ", ".join(out.tools_called) or "no tools")


def checked_logs(out: RunResult, ref: dict[str, Any]) -> EvalScore:
    ok = "get_logs" in out.tools_called
    return EvalScore("checked_logs", float(ok), ", ".join(out.tools_called) or "no tools")


CODE_EVALUATORS = (
    category_correct,
    root_cause_correct,
    rollback_correct,
    checked_deploys,
    checked_logs,
)


class JudgeVerdict(BaseModel):
    grounded: bool = Field(
        description="True if the explanation cites the key fact and does not contradict it"
    )
    reasoning: str = Field(description="One or two sentences explaining the verdict")


JUDGE_PROMPT = """You grade an incident diagnosis. You will see the KEY FACT that a correct
diagnosis must reflect, and the agent's EXPLANATION (summary and evidence).
grounded=true only if the explanation contains the key fact's substance (the right service, the
right cause, the right action) and does not contradict it.
Vague or generic explanations are false."""


def make_explanation_judge(
    judge_llm: BaseChatModel,
    *,
    run_name: str = "",
    prompt_version: str = "",
    structured_method: str | None = None,
) -> Any:
    """Build the LLM judge. Its calls are traced with the run name and prompt version of the
    eval they belong to, and with the triage run's thread_id so both show up as one thread."""
    structured_verdict = structured(judge_llm, JudgeVerdict, structured_method)

    def explanation_grounded(out: RunResult, ref: dict[str, Any]) -> EvalScore:
        d = out.diagnosis or {}
        explanation = f"summary: {d.get('summary', '')}\nevidence: {d.get('evidence', [])}"
        verdict = structured_verdict.invoke(
            [
                ("system", JUDGE_PROMPT),
                ("human", f"KEY FACT: {ref['key_fact']}\n\nEXPLANATION:\n{explanation}"),
            ],
            {
                "callbacks": otel.callbacks(),
                "run_name": "explanation_judge",
                "tags": ["judge", *eval_tags(run_name, prompt_version)],
                "metadata": {
                    "thread_id": out.thread_id,
                    "alert": out.alert,
                    "eval_run": run_name,
                    "prompt_version": prompt_version,
                },
            },
        )
        assert isinstance(verdict, JudgeVerdict)
        return EvalScore("explanation_grounded", float(verdict.grounded), verdict.reasoning)

    return explanation_grounded
