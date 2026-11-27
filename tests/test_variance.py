from typing import Any

import pytest

from agentscope.variance import aggregate, render, repeat_names


def _run(name: str, cat: float) -> dict[str, Any]:
    return {
        "run_name": name,
        "summary": {"category_correct": cat, "n": 2},
        "rows": [
            {"alert": "a", "scores": [{"key": "category_correct", "score": cat, "comment": ""}]},
            {"alert": "b", "scores": [{"key": "category_correct", "score": 1.0, "comment": ""}]},
        ],
    }


def test_repeat_names() -> None:
    assert repeat_names("base", 3) == ["base_r1", "base_r2", "base_r3"]


def test_aggregate_reports_spread_and_unstable_cases() -> None:
    agg = aggregate([_run("r1", 1.0), _run("r2", 0.0), _run("r3", 1.0)])
    m = agg["metrics"]["category_correct"]
    assert m["mean"] == pytest.approx(0.667, abs=1e-3)
    assert m["min"] == 0.0 and m["max"] == 1.0 and m["std"] > 0
    assert agg["unstable_cases"] == [{"alert": "a", "score": "category_correct", "pass_rate": 0.67}]
    assert "passed 67% of runs" in render(agg)


def test_identical_runs_have_zero_std_and_no_unstable_cases() -> None:
    agg = aggregate([_run("r1", 1.0), _run("r2", 1.0)])
    assert agg["metrics"]["category_correct"]["std"] == 0.0
    assert agg["unstable_cases"] == []


def test_empty_is_rejected() -> None:
    with pytest.raises(ValueError):
        aggregate([])
