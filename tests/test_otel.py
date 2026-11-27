"""OTel spans: the graph run produces a nested trace, and the viewer draws it."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from agentscope import otel
from agentscope.graph import build_graph
from agentscope.runner import run_alert
from tests.fakes import CHECKOUT_ROLLBACK, ScriptedChat, final_turn, tool_turn


class Collect(SpanExporter):
    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Iterator[Collect]:
    c = Collect()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(c))
    monkeypatch.setenv("AGENTSCOPE_OTEL", "1")
    monkeypatch.setattr(otel, "_PROVIDER", provider)
    monkeypatch.setattr(otel, "_HANDLER", otel.AgentScopeOTel(provider.get_tracer("t")))
    yield c


def _run() -> None:
    llm = ScriptedChat(
        script=[tool_turn("get_logs", {"service": "checkout"}), final_turn()],
        diagnoses=[CHECKOUT_ROLLBACK],
    )
    run_alert(build_graph(llm), "checkout: 503 errors")


def test_run_produces_one_trace_with_nodes_tools_and_llm_spans(collector: Collect) -> None:
    _run()
    names = [s.name for s in collector.spans]
    assert "triage" in names
    assert "tool get_logs" in names
    assert {"investigate", "tools", "diagnose"} <= set(names)
    assert len({s.context.trace_id for s in collector.spans if s.context}) == 1
    root = next(s for s in collector.spans if s.name == "triage")
    assert root.parent is None
    tool = next(s for s in collector.spans if s.name == "tool get_logs")
    assert tool.attributes and tool.attributes["tool.name"] == "get_logs"
    assert tool.parent is not None


def test_disabled_produces_nothing(collector: Collect, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTSCOPE_OTEL", "0")
    _run()
    assert collector.spans == []


def test_render_trace_nests_children(collector: Collect, tmp_path: Path) -> None:
    _run()
    lines = []
    for s in collector.spans:
        assert s.context is not None
        lines.append(json.dumps(otel.span_record(s, s.context.trace_id, s.context.span_id)))
    text = otel.render_trace(lines)
    assert text.startswith("trace ")
    assert "\n  triage" in text
    assert "\n    investigate" in text
    assert "tool get_logs" in text


def test_model_call_inside_a_node_is_nested_not_a_new_trace(collector: Collect) -> None:
    _run()
    ids = {s.context.trace_id for s in collector.spans if s.context}
    assert len(ids) == 1
    llm_spans = [s for s in collector.spans if (s.attributes or {}).get("agentscope.kind") == "llm"]
    assert llm_spans and all(s.parent is not None for s in llm_spans)


def test_approval_pause_is_not_marked_as_an_error(collector: Collect) -> None:
    _run()  # CHECKOUT_ROLLBACK pauses at the approval gate
    approval = next(s for s in collector.spans if s.name == "approval")
    assert approval.status.status_code.name != "ERROR"
    assert (approval.attributes or {}).get("agentscope.paused_for_human") is True
