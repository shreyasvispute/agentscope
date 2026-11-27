"""The triage graph.

START -> investigate <-> tools -> diagnose -> (approval -> rollback | report) -> END

Rollback is never a tool. The only path to it is through the approval interrupt.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from agentscope.data import load_dataset
from agentscope.llm import structured
from agentscope.prompts import get_prompts
from agentscope.schema import Diagnosis
from agentscope.tools import ALL_TOOLS

MAX_TOOL_CALLS = 8


class TriageState(MessagesState):
    alert: str
    tool_calls_made: int
    diagnosis: dict[str, Any] | None
    approved: bool | None
    result: str | None


def mock_rollback(service: str, to_version: str) -> str:
    """Stand-in for the deploy system. Real rollback would call your CD API."""
    return f"ROLLED BACK {service} to {to_version}"


def previous_version(service: str) -> str | None:
    deploys = load_dataset().deploys.get(service) or []
    return deploys[-1]["previous"] if deploys else None


def tool_names_called(messages: list[BaseMessage]) -> list[str]:
    """Names of tools that actually ran, i.e. whose call got a ToolMessage back.

    A request the step cap refused to execute is not counted, so the trajectory evaluators
    cannot be satisfied by a lookup that never happened.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    names: list[str] = []
    for m in messages:
        if isinstance(m, AIMessage):
            names.extend(str(tc["name"]) for tc in m.tool_calls if tc["id"] in answered)
    return names


def build_graph(
    llm: BaseChatModel,
    *,
    prompt_version: str = "v1",
    max_tool_calls: int = MAX_TOOL_CALLS,
    tools: list[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    structured_method: str | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    investigate_prompt, diagnose_prompt = get_prompts(prompt_version)
    tool_list = tools if tools is not None else list(ALL_TOOLS)
    llm_with_tools = llm.bind_tools(tool_list)
    structured_diagnosis = structured(llm, Diagnosis, structured_method)

    def investigate(state: TriageState) -> dict[str, Any]:
        msgs: list[BaseMessage] = [SystemMessage(investigate_prompt), *state["messages"]]
        response = llm_with_tools.invoke(msgs)
        used = state.get("tool_calls_made", 0) + len(getattr(response, "tool_calls", []) or [])
        return {"messages": [response], "tool_calls_made": used}

    def diagnose(state: TriageState) -> dict[str, Any]:
        convo = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
        prompt = [
            SystemMessage(diagnose_prompt),
            HumanMessage(f"Alert: {state['alert']}"),
            HumanMessage(_transcript(convo)),
        ]
        result = structured_diagnosis.invoke(prompt)
        diagnosis = result if isinstance(result, Diagnosis) else Diagnosis.model_validate(result)
        return {"diagnosis": diagnosis.model_dump()}

    def approval(state: TriageState) -> dict[str, Any]:
        d = state["diagnosis"] or {}
        answer = interrupt(
            {
                "question": f"Roll back {d.get('root_cause_service')}?",
                "evidence": d.get("evidence", []),
            }
        )
        return {"approved": str(answer).strip().lower() in {"yes", "y", "true"}}

    def rollback(state: TriageState) -> dict[str, Any]:
        d = state["diagnosis"] or {}
        service = str(d.get("root_cause_service"))
        target = previous_version(service)
        if target is None:
            return {"result": f"No previous version known for {service}; nothing rolled back."}
        return {"result": mock_rollback(service, target)}

    def report(state: TriageState) -> dict[str, Any]:
        d = state["diagnosis"] or {}
        if state.get("approved") is False:
            note = "Rollback proposed but rejected by on-call. No change made."
        elif d.get("needs_rollback"):
            note = "Rollback recommended."
        else:
            note = "No rollback."
        head = f"[{d.get('category')}] {d.get('root_cause_service')}"
        return {"result": f"{head}: {d.get('summary')} {note}"}

    def route_after_investigate(state: TriageState) -> Literal["tools", "diagnose"]:
        last = state["messages"][-1]
        wants_tools = bool(getattr(last, "tool_calls", None))
        # tool_calls_made already includes this response's requests, so <= means "at most
        # max_tool_calls tools execute".
        if wants_tools and state.get("tool_calls_made", 0) <= max_tool_calls:
            return "tools"
        return "diagnose"

    def route_after_diagnose(state: TriageState) -> Literal["approval", "report"]:
        d = state["diagnosis"] or {}
        return "approval" if d.get("needs_rollback") else "report"

    def route_after_approval(state: TriageState) -> Literal["rollback", "report"]:
        return "rollback" if state.get("approved") else "report"

    g = StateGraph(TriageState)
    g.add_node("investigate", investigate)
    g.add_node("tools", ToolNode(tool_list))
    g.add_node("diagnose", diagnose)
    g.add_node("approval", approval)
    g.add_node("rollback", rollback)
    g.add_node("report", report)
    g.add_edge(START, "investigate")
    g.add_conditional_edges("investigate", route_after_investigate)
    g.add_edge("tools", "investigate")
    g.add_conditional_edges("diagnose", route_after_diagnose)
    g.add_conditional_edges("approval", route_after_approval)
    g.add_edge("rollback", END)
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def _transcript(messages: Sequence[BaseMessage]) -> str:
    """Flatten the tool conversation into plain text for the structured-output call."""
    parts: list[str] = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                parts.append(f"CALL {tc['name']}({tc['args']})")
            if m.content:
                parts.append(f"AGENT: {m.content}")
        elif m.type == "tool":
            parts.append(f"RESULT:\n{m.content}")
    return "Investigation so far:\n" + "\n".join(parts)


def initial_state(alert: str) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(f"Alert: {alert}")],
        "alert": alert,
        "tool_calls_made": 0,
    }
