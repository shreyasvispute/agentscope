"""Graph behaviour: approval gate, tool-call cap, routing. All with a scripted model."""

from agentscope.graph import build_graph
from agentscope.runner import run_alert
from tests.fakes import CHECKOUT_ROLLBACK, NO_ROLLBACK, ScriptedChat, final_turn, tool_turn

CHECKOUT = "checkout: 503 errors spiking since about 09:05 UTC, error rate 38%"


def _checkout_llm() -> ScriptedChat:
    return ScriptedChat(
        script=[
            tool_turn("get_logs", {"service": "checkout"}, "c1"),
            tool_turn("get_recent_deploys", {"service": "checkout"}, "c2"),
            final_turn(),
        ],
        diagnoses=[CHECKOUT_ROLLBACK],
    )


def test_rollback_pauses_for_approval_and_does_not_roll_back_by_default() -> None:
    app = build_graph(_checkout_llm())
    out = run_alert(app, CHECKOUT)
    assert out.interrupted is True
    assert out.pending_question is not None
    assert out.pending_question["question"] == "Roll back checkout?"
    assert out.result is None  # nothing rolled back, nothing reported yet
    assert out.tools_called == ["get_logs", "get_recent_deploys"]


def test_human_says_no_and_nothing_rolls_back() -> None:
    app = build_graph(_checkout_llm())
    out = run_alert(app, CHECKOUT, decide=lambda _q: "no")
    assert out.interrupted is False
    assert out.approved is False
    assert out.result is not None
    assert "rejected" in out.result
    assert "ROLLED BACK" not in out.result


def test_human_says_yes_and_rollback_targets_previous_version() -> None:
    app = build_graph(_checkout_llm())
    out = run_alert(app, CHECKOUT, decide=lambda _q: "yes")
    assert out.approved is True
    assert out.result == "ROLLED BACK checkout to v2.13"


def test_no_rollback_skips_the_approval_gate_entirely() -> None:
    llm = ScriptedChat(script=[final_turn()], diagnoses=[NO_ROLLBACK])
    app = build_graph(llm)
    out = run_alert(app, "orders: create_order failure rate 44%")
    assert out.interrupted is False
    assert out.pending_question is None
    assert out.approved is None
    assert out.result is not None and "No rollback." in out.result


def test_tool_call_cap_stops_a_runaway_loop() -> None:
    # The model asks for a tool on every turn. With cap=2 the graph must still reach diagnose.
    looping = [tool_turn("get_logs", {"service": "checkout"}, f"c{i}") for i in range(10)]
    llm = ScriptedChat(script=looping, diagnoses=[NO_ROLLBACK])
    app = build_graph(llm, max_tool_calls=2)
    out = run_alert(app, "orders: failing")
    assert out.diagnosis is not None
    assert len(out.tools_called) == 2  # exactly the cap executed
    assert llm.calls == 3  # the third request was refused, so the graph went to diagnose
    assert len(llm.script) == 10 - 3


def test_refused_tool_request_is_not_reported_as_called() -> None:
    # Cap 0: the model asks for deploys, the cap refuses, so the trajectory must show nothing ran.
    llm = ScriptedChat(
        script=[tool_turn("get_recent_deploys", {"service": "checkout"})], diagnoses=[NO_ROLLBACK]
    )
    out = run_alert(build_graph(llm, max_tool_calls=0), "checkout: errors")
    assert out.tools_called == []


def test_structured_method_reaches_the_model() -> None:
    llm = _checkout_llm()
    build_graph(llm, structured_method="function_calling")
    assert llm.structured_kwargs == [{"method": "function_calling"}]
    default = _checkout_llm()
    build_graph(default)
    assert default.structured_kwargs == [{}]


def test_unknown_prompt_version_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="unknown prompt version"):
        build_graph(ScriptedChat(script=[], diagnoses=[]), prompt_version="v9")
