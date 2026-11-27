"""LangSmith adapters, tested without the network."""

from __future__ import annotations

from typing import Any

from agentscope.config import DATA_DIR
from agentscope.data import load_eval_cases
from agentscope.evaluators import rollback_correct
from agentscope.experiments import as_run_result, to_example, upload_dataset, wrap_evaluator


class FakeExample:
    def __init__(self, case_id: str) -> None:
        self.metadata = {"case_id": case_id}


class FakeClient:
    def __init__(self, existing: list[str] | None = None) -> None:
        self.existing = existing
        self.created: list[Any] = []
        self.dataset_created = False

    def has_dataset(self, *, dataset_name: str) -> bool:
        return self.existing is not None

    def list_examples(self, *, dataset_name: str) -> list[FakeExample]:
        return [FakeExample(i) for i in self.existing or []]

    def create_dataset(self, name: str, description: str = "") -> None:
        self.dataset_created = True

    def create_examples(self, *, dataset_name: str, examples: list[dict[str, Any]]) -> None:
        self.created.extend(examples)


def test_example_carries_split_and_case_id() -> None:
    case = load_eval_cases(DATA_DIR / "eval_cases.json")[0]
    ex = to_example(case)
    assert ex["split"] == case["split"]
    assert ex["metadata"] == {"case_id": case["id"], "split": case["split"]}
    assert ex["inputs"] == case["inputs"] and ex["outputs"] == case["outputs"]


def test_first_upload_creates_dataset_and_adds_everything() -> None:
    cases = load_eval_cases(DATA_DIR / "eval_cases.json")
    client = FakeClient()
    counts = upload_dataset(client, cases)  # type: ignore[arg-type]
    assert client.dataset_created
    assert counts == {"uploaded": 30, "already_there": 0}


def test_second_upload_adds_only_new_cases() -> None:
    cases = load_eval_cases(DATA_DIR / "eval_cases.json")
    client = FakeClient(existing=[str(c["id"]) for c in cases[:25]])
    counts = upload_dataset(client, cases)  # type: ignore[arg-type]
    assert not client.dataset_created
    assert counts == {"uploaded": 5, "already_there": 25}
    assert len(client.created) == 5


def test_wrapped_evaluator_returns_langsmith_feedback() -> None:
    ev = wrap_evaluator(rollback_correct)
    outputs = {"alert": "a", "thread_id": "t", "diagnosis": {"needs_rollback": True}}
    fb = ev(outputs, {"needs_rollback": False})
    assert fb["key"] == "rollback_correct" and fb["score"] == 0.0
    assert "FALSE POSITIVE" in fb["comment"]
    assert ev.__name__ == "rollback_correct"


def test_run_result_rebuilds_from_target_outputs() -> None:
    r = as_run_result({"alert": "x", "tools_called": ["get_logs"], "diagnosis": None})
    assert r.tools_called == ["get_logs"] and r.diagnosis is None
