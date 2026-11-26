"""Trace tags and metadata: what makes a run findable in LangSmith. No network."""

from __future__ import annotations

from langchain_core.tracers.context import collect_runs

from agentscope.evaluators import eval_tags, make_explanation_judge
from agentscope.runner import RunResult
from tests.fakes import ScriptedChat


def _result() -> RunResult:
    return RunResult(
        alert="checkout: 503",
        thread_id="thread-1",
        diagnosis={"summary": "bad deploy", "evidence": ["deploy 41"]},
        tools_called=[],
        messages=[],
        interrupted=False,
        approved=None,
        result=None,
    )


def test_eval_tags_include_run_and_prompt_and_skip_empty_values() -> None:
    assert eval_tags("or_ernie_v1", "v1") == ["eval:or_ernie_v1", "v1"]
    assert eval_tags("", "") == []


def test_judge_call_is_tagged_with_run_name_prompt_and_thread() -> None:
    llm = ScriptedChat(diagnoses=[{"grounded": True, "reasoning": "cites deploy 41"}])
    judge = make_explanation_judge(llm, run_name="or_ernie_v1", prompt_version="v1")

    with collect_runs() as cb:
        score = judge(_result(), {"key_fact": "deploy 41 broke checkout"})

    assert score.score == 1.0
    run = cb.traced_runs[0]
    assert run.name == "explanation_judge"
    assert {"judge", "eval:or_ernie_v1", "v1"} <= set(run.tags or [])
    meta = (run.extra or {}).get("metadata", {})
    assert meta["thread_id"] == "thread-1"
    assert meta["eval_run"] == "or_ernie_v1"
    assert meta["prompt_version"] == "v1"
