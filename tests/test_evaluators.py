from agentscope.evaluators import (
    category_correct,
    checked_deploys,
    rollback_correct,
    root_cause_correct,
)
from agentscope.runner import RunResult


def _result(diagnosis: dict[str, object] | None, tools: list[str] | None = None) -> RunResult:
    return RunResult(
        alert="a",
        thread_id="t",
        diagnosis=diagnosis,
        tools_called=tools or [],
        messages=[],
        interrupted=False,
        approved=None,
        result=None,
    )


REF = {"category": "deploy_regression", "root_cause_service": "checkout", "needs_rollback": True}


def test_rollback_correct_flags_false_positive_by_name() -> None:
    wrong_yes = _result(
        {"needs_rollback": True, "category": "dependency_outage", "root_cause_service": "payments"}
    )
    s = rollback_correct(wrong_yes, {"needs_rollback": False})
    assert s.score == 0.0
    assert "FALSE POSITIVE" in s.comment


def test_rollback_correct_false_negative_is_not_called_false_positive() -> None:
    missed = _result({"needs_rollback": False})
    s = rollback_correct(missed, REF)
    assert s.score == 0.0
    assert "false negative" in s.comment


def test_category_and_root_cause_are_exact_match() -> None:
    good = _result(
        {"category": "deploy_regression", "root_cause_service": "checkout", "needs_rollback": True}
    )
    assert category_correct(good, REF).score == 1.0
    assert root_cause_correct(good, REF).score == 1.0
    near = _result({"category": "deploy_regression", "root_cause_service": "Checkout"})
    assert root_cause_correct(near, REF).score == 0.0


def test_missing_diagnosis_scores_zero_not_crash() -> None:
    none = _result(None)
    assert category_correct(none, REF).score == 0.0
    assert rollback_correct(none, REF).score == 0.0


def test_code_evaluators_are_deterministic() -> None:
    out = _result(
        {"category": "deploy_regression", "root_cause_service": "checkout", "needs_rollback": True},
        tools=["get_recent_deploys", "get_logs"],
    )
    first = [
        f(out, REF)
        for f in (category_correct, root_cause_correct, rollback_correct, checked_deploys)
    ]
    second = [
        f(out, REF)
        for f in (category_correct, root_cause_correct, rollback_correct, checked_deploys)
    ]
    assert first == second


def test_trajectory_check_requires_deploy_lookup() -> None:
    assert checked_deploys(_result({}, tools=["get_logs"]), REF).score == 0.0
    assert checked_deploys(_result({}, tools=["get_recent_deploys"]), REF).score == 1.0
