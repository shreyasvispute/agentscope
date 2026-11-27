"""A scripted chat model for tests. No network, fully deterministic."""

from __future__ import annotations

from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field


class ScriptedChat(BaseChatModel):
    """Replays scripted AI messages (tool turns) and diagnosis dicts (structured output)."""

    script: list[AIMessage] = Field(default_factory=list)
    diagnoses: list[dict[str, Any]] = Field(default_factory=list)
    calls: int = 0
    structured_kwargs: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        if not self.script:
            raise AssertionError("ScriptedChat ran out of scripted tool turns")
        msg = self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChat:
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        self.structured_kwargs.append(kwargs)

        def _next(_: Any) -> BaseModel:
            if not self.diagnoses:
                raise AssertionError("ScriptedChat ran out of scripted diagnoses")
            return cast("BaseModel", schema.model_validate(self.diagnoses.pop(0)))

        return RunnableLambda(_next)


def tool_turn(name: str, args: dict[str, Any], call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def final_turn(text: str = "ready to diagnose") -> AIMessage:
    return AIMessage(content=text)


CHECKOUT_ROLLBACK = {
    "category": "deploy_regression",
    "root_cause_service": "checkout",
    "needs_rollback": True,
    "evidence": ["v2.14 lowered DB_POOL_SIZE from 50 to 5"],
    "recommended_action": "roll back checkout to v2.13",
    "summary": "pool exhaustion after v2.14",
}

NO_ROLLBACK = {
    "category": "dependency_outage",
    "root_cause_service": "payments",
    "needs_rollback": False,
    "evidence": ["PayGate POST /v1/authorize timeout after 8000ms"],
    "recommended_action": "fail over the payment provider",
    "summary": "orders fails because payments timeouts",
}
