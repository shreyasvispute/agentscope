from typing import Any

from agentscope.compare import regressions, render, summary_table


def _run(name: str, model: str, score: float) -> dict[str, Any]:
    return {
        "run_name": name,
        "model": model,
        "prompt_version": "v1",
        "judge": None,
        "summary": {"root_cause_correct": score, "latency_p50_s": 1.5, "n": 1},
        "rows": [
            {
                "alert": "checkout: 503",
                "scores": [{"key": "root_cause_correct", "score": score, "comment": ""}],
            }
        ],
    }


def test_regression_is_reported_with_before_and_after() -> None:
    found = regressions(_run("a", "m1", 1.0), _run("b", "m2", 0.0))
    assert found == ["checkout: 503 | root_cause_correct 1 -> 0"]


def test_improvement_is_not_a_regression() -> None:
    assert regressions(_run("a", "m1", 0.0), _run("b", "m2", 1.0)) == []


def test_table_has_one_column_per_run_and_marks_missing_scores() -> None:
    table = summary_table([_run("a", "m1", 1.0), _run("b", "m2", 0.0)])
    assert "| root_cause_correct | 1.00 | 0.00 |" in table
    assert "| category_correct | n/a | n/a |" in table


def test_render_lists_models_and_flags_worse_runs() -> None:
    text = render([_run("a", "ollama:x", 1.0), _run("b", "openai_compat:y", 0.0)])
    assert "ollama:x" in text and "openai_compat:y" in text
    assert "Worse than a: b" in text
