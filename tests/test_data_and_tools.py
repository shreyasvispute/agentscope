from agentscope.data import load_dataset, load_eval_cases
from agentscope.retrieval import BM25Index
from agentscope.schema import CATEGORIES
from agentscope.tools import get_logs, get_recent_deploys, search_runbooks


def test_dataset_loads_all_services_and_runbook_chunks() -> None:
    ds = load_dataset()
    assert len(ds.logs) == 8
    assert {"checkout", "payments", "orders", "auth"} <= set(ds.logs)
    assert len(ds.runbook_chunks) >= 7  # one or more chunks per runbook


def test_eval_cases_use_only_known_categories() -> None:
    cases = load_eval_cases()
    assert len(cases) == 10
    for case in cases:
        assert case["outputs"]["category"] in CATEGORIES  # type: ignore[index]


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
