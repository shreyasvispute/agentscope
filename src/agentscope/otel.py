"""OpenTelemetry tracing for the agent, independent of LangSmith.

A LangChain callback handler turns each graph node, tool call and model call into an OTel span,
nested the way they ran:

    triage                      one alert
      investigate               graph node
        chat model              one LLM call (model, tokens, latency)
      tools -> get_logs         tool call (input, output size)
      diagnose
      approval / report

Switch on with AGENTSCOPE_OTEL=1. Spans always go to results/otel_spans.jsonl (read them with
`agentscope trace-view`). If OTEL_EXPORTER_OTLP_ENDPOINT is set, they are also sent over OTLP/HTTP
to any backend (Jaeger, Grafana Tempo, Honeycomb, an OTel Collector).
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Status, StatusCode

from agentscope.config import RESULTS_DIR

SPANS_FILE = RESULTS_DIR / "otel_spans.jsonl"
_MAX_ATTR = 500
_LOCK = threading.Lock()
_PROVIDER: TracerProvider | None = None
_HANDLER: AgentScopeOTel | None = None


def enabled() -> bool:
    return os.environ.get("AGENTSCOPE_OTEL", "").strip().lower() in ("1", "true", "yes", "on")


def _clip(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= _MAX_ATTR else text[: _MAX_ATTR - 1] + "…"


class JsonlSpanExporter(SpanExporter):
    """One JSON object per finished span. Easy to grep, diff and load."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, self._path.open("a", encoding="utf-8") as fh:
            for s in spans:
                ctx = s.get_span_context()
                assert ctx is not None
                fh.write(json.dumps(span_record(s, ctx.trace_id, ctx.span_id)) + "\n")
        return SpanExportResult.SUCCESS


def span_record(s: ReadableSpan, trace_id: int, span_id: int) -> dict[str, Any]:
    start, end = s.start_time or 0, s.end_time or 0
    return {
        "trace_id": f"{trace_id:032x}",
        "span_id": f"{span_id:016x}",
        "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
        "name": s.name,
        "start_ns": start,
        "duration_ms": round((end - start) / 1e6, 1),
        "status": s.status.status_code.name,
        "attributes": {k: v for k, v in (s.attributes or {}).items()},
    }


def build_provider(extra_exporters: Sequence[SpanExporter] = ()) -> TracerProvider:
    provider = TracerProvider(resource=Resource.create({"service.name": "agentscope"}))
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(SPANS_FILE)))
    for exporter in extra_exporters:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider


class AgentScopeOTel(BaseCallbackHandler):
    """Callback handler: one OTel span per LangChain/LangGraph run, parented by run id."""

    def __init__(self, tracer: trace.Tracer) -> None:
        self._tracer = tracer
        self._spans: dict[UUID, Span] = {}
        self._alias: dict[UUID, UUID] = {}  # skipped run -> the run whose span stands in for it

    def _start(self, run_id: UUID, parent: UUID | None, name: str, attrs: dict[str, Any]) -> None:
        ctx = None
        parent = self._alias.get(parent, parent) if parent is not None else None
        if parent is not None and parent in self._spans:
            ctx = trace.set_span_in_context(self._spans[parent])
        span = self._tracer.start_span(name, context=ctx, attributes=attrs)
        self._spans[run_id] = span

    def _end(
        self, run_id: UUID, attrs: dict[str, Any] | None = None, error: str | None = None
    ) -> None:
        span = self._spans.pop(run_id, None)
        if span is None:
            return
        for k, v in (attrs or {}).items():
            span.set_attribute(k, v)
        if error:
            span.set_status(Status(StatusCode.ERROR, error))
            span.set_attribute("error.message", _clip(error))
        span.end()

    # chains / graph nodes
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        node = meta.get("langgraph_node")
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        if parent_run_id is None:
            name = "triage"
        elif node and name != node:
            if (
                parent_run_id is not None
            ):  # inner runnable of a node: its children hang off the node
                self._alias[run_id] = self._alias.get(parent_run_id, parent_run_id)
            return
        attrs: dict[str, Any] = {"agentscope.kind": "node" if node else "run"}
        for key in ("eval_run", "prompt_version", "model", "thread_id"):
            if meta.get(key):
                attrs[f"agentscope.{key}"] = str(meta[key])
        if parent_run_id is None and meta.get("alert"):
            attrs["agentscope.alert"] = _clip(meta["alert"])
        self._start(run_id, parent_run_id, str(name), attrs)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if type(error).__name__ == "GraphInterrupt":  # the approval gate pausing is not a failure
            self._end(run_id, {"agentscope.paused_for_human": True})
            return
        self._end(run_id, error=f"{type(error).__name__}: {error}")

    # model calls
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        model = meta.get("ls_model_name") or (serialized.get("kwargs") or {}).get("model") or ""
        attrs = {
            "agentscope.kind": "llm",
            "gen_ai.request.model": str(model),
            "gen_ai.system": str(meta.get("ls_provider", "")),
            "agentscope.input_messages": sum(len(m) for m in messages),
        }
        self._start(run_id, parent_run_id, kwargs.get("name") or "chat model", attrs)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        attrs: dict[str, Any] = {}
        try:
            msg = response.generations[0][0].message
            usage = getattr(msg, "usage_metadata", None) or {}
            attrs["gen_ai.usage.input_tokens"] = int(usage.get("input_tokens", 0))
            attrs["gen_ai.usage.output_tokens"] = int(usage.get("output_tokens", 0))
            attrs["agentscope.tool_calls_requested"] = len(getattr(msg, "tool_calls", []) or [])
        except (IndexError, AttributeError):
            pass
        self._end(run_id, attrs)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=f"{type(error).__name__}: {error}")

    # tools
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or serialized.get("name") or "tool"
        self._start(
            run_id,
            parent_run_id,
            f"tool {name}",
            {"agentscope.kind": "tool", "tool.name": str(name), "tool.input": _clip(input_str)},
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        content = getattr(output, "content", output)
        self._end(run_id, {"tool.output_chars": len(str(content))})

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=f"{type(error).__name__}: {error}")


def handler() -> AgentScopeOTel | None:
    """The shared handler, created on first use; None when AGENTSCOPE_OTEL is off."""
    global _PROVIDER, _HANDLER
    if not enabled():
        return None
    if _HANDLER is None:
        _PROVIDER = build_provider()
        _HANDLER = AgentScopeOTel(_PROVIDER.get_tracer("agentscope"))
    return _HANDLER


def callbacks() -> list[BaseCallbackHandler]:
    h = handler()
    return [h] if h is not None else []


def flush() -> None:
    if _PROVIDER is not None:
        _PROVIDER.force_flush()


__all__ = ["AgentScopeOTel", "callbacks", "enabled", "flush", "handler"]


def _span_label(s: dict[str, Any]) -> str:
    a = s["attributes"]
    bits = []
    if a.get("gen_ai.request.model"):
        bits.append(f"model={a['gen_ai.request.model']}")
    if "gen_ai.usage.output_tokens" in a:
        bits.append(f"tokens={a['gen_ai.usage.input_tokens']}+{a['gen_ai.usage.output_tokens']}")
    if a.get("tool.input"):
        bits.append(f"in={a['tool.input'][:60]}")
    if s["status"] == "ERROR":
        bits.append("ERROR")
    return f"{s['name']}  {s['duration_ms']}ms  {' '.join(bits)}".rstrip()


def _walk(
    children: dict[str | None, list[dict[str, Any]]], parent: str | None, depth: int, out: list[str]
) -> None:
    for s in children.get(parent, []):
        out.append("  " * (depth + 1) + _span_label(s))
        _walk(children, s["span_id"], depth + 1, out)


def render_trace(lines: Sequence[str], trace_id: str | None = None, last: int = 1) -> str:
    """Draw spans from the JSONL file as an indented tree with durations."""
    spans = [json.loads(line) for line in lines if line.strip()]
    order: list[str] = []
    for s in spans:
        if s["trace_id"] not in order:
            order.append(s["trace_id"])
    chosen = [t for t in order if t.startswith(trace_id)] if trace_id else order[-last:]
    out: list[str] = []
    for tid in chosen:
        mine = sorted((s for s in spans if s["trace_id"] == tid), key=lambda s: s["start_ns"])
        ids = {s["span_id"] for s in mine}
        children: dict[str | None, list[dict[str, Any]]] = {}
        for s in mine:
            parent = s["parent_id"] if s["parent_id"] in ids else None
            children.setdefault(parent, []).append(s)
        out.append(f"trace {tid}")
        _walk(children, None, 0, out)
    return "\n".join(out) if out else "no traces found"
