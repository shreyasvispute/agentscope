"""Run one alert through the graph, handling the human approval pause."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from agentscope.graph import initial_state, tool_names_called


@dataclass
class RunResult:
    alert: str
    thread_id: str
    diagnosis: dict[str, Any] | None
    tools_called: list[str]
    messages: list[BaseMessage]
    interrupted: bool
    approved: bool | None
    result: str | None
    pending_question: dict[str, Any] | None = field(default=None)


def run_alert(
    app: CompiledStateGraph[Any, Any, Any, Any],
    alert: str,
    *,
    decide: Callable[[dict[str, Any]], str] | None = None,
    thread_id: str | None = None,
) -> RunResult:
    """Run to completion. If the graph pauses for approval, `decide` answers it.

    With decide=None, a pause is left open and reported in `pending_question`, which is what the
    eval uses: it grades the diagnosis and never rolls anything back.
    """
    tid = thread_id or str(uuid.uuid4())
    config: RunnableConfig = {
        "configurable": {"thread_id": tid},
        "tags": ["triage"],
        "metadata": {"alert": alert},
    }
    app.invoke(initial_state(alert), config)

    pending: dict[str, Any] | None = None
    snap = app.get_state(config)
    if snap.tasks and any(getattr(t, "interrupts", None) for t in snap.tasks):
        pending = snap.tasks[0].interrupts[0].value
        if decide is not None:
            answer = decide(pending)
            app.invoke(Command(resume=answer), config)
            snap = app.get_state(config)
            pending = None

    values = snap.values
    messages = list(values.get("messages", []))
    return RunResult(
        alert=alert,
        thread_id=tid,
        diagnosis=values.get("diagnosis"),
        tools_called=tool_names_called(messages),
        messages=messages,
        interrupted=pending is not None,
        approved=values.get("approved"),
        result=values.get("result"),
        pending_question=pending,
    )
