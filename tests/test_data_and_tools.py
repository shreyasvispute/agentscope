from agentscope.data import load_dataset, load_eval_cases
from agentscope.retrieval import BM25Index
from agentscope.schema import CATEGORIES
from agentscope.tools import get_logs, get_recent_deploys, search_runbooks


def test_dataset_loads_all_services_and_runbook_chunks() -> None:
    ds = load_dataset()
    assert len(ds.logs) == 19
    assert {"checkout", "payments", "orders", "auth"} <= set(ds.logs)
    assert len(ds.runbook_chunks) >= 7  # one or more chunks per runbook


def test_eval_cases_use_only_known_categories() -> None:
    cases = load_eval_cases()
    assert len(cases) == 30
    for case in cases:
        assert case["outputs"]["category"] in CATEGORIES  # type: ignore[index]


def test_eval_cases_have_unique_ids_and_a_valid_split() -> None:
    cases = load_eval_cases()
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == len(ids)
    assert {c["split"] for c in cases} == {"dev", "heldout"}
    dev, held = load_eval_cases(split="dev"), load_eval_cases(split="heldout")
    assert len(dev) + len(held) == len(cases)
    assert len(held) >= 10
    assert not {c["inputs"]["alert"] for c in dev} & {c["inputs"]["alert"] for c in held}  # type: ignore[index]


def test_every_case_points_at_a_service_with_logs() -> None:
    ds = load_dataset()
    for c in load_eval_cases():
        svc = c["outputs"]["root_cause_service"]  # type: ignore[index]
        assert svc in ds.logs, svc
        assert svc in ds.deploys, svc


def test_unknown_split_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="unknown split"):
        load_eval_cases(split="test")


def test_get_logs_returns_lines_and_flags_unknown_service() -> None:
    assert "HikariPool" in get_logs.invoke({"service": "checkout"})
    assert "unknown service" in get_logs.invoke({"service": "nope"})


def test_get_recent_deploys_reports_empty_and_present() -> None:
    assert "v2.14" in get_recent_deploys.invoke({"service": "checkout"})
    assert "no deploys" in get_recent_deploys.invoke({"service": "payments"})


def test_bm25_finds_the_right_runbook() -> None:
    index = BM25Index(load_dataset().runbook_chunks)
    top_tls = index.search("certificate expired", k=1)
    assert top_tls and top_tls[0][0].source == "tls_certificates.md"
    top_pool = index.search("connection pool exhausted", k=1)
    assert top_pool and top_pool[0][0].source == "db_connection_pool.md"


def test_search_runbooks_tool_includes_source_name() -> None:
    out = search_runbooks.invoke({"query": "pods OOMKilled restarting"})
    assert "[source: memory_oom.md]" in out
