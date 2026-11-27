"""Chat-model factory. The only module that knows which providers exist."""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from agentscope.config import ModelConfig

OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"
# Incidents are small; a short context keeps local inference fast and memory low.
OLLAMA_NUM_CTX = 8192
HOSTED_MAX_RETRIES = 6
HOSTED_TIMEOUT_S = 120


def structured(
    llm: BaseChatModel, schema: type[BaseModel], method: str | None = None
) -> Runnable[LanguageModelInput, Any]:
    """`llm.with_structured_output(schema)`, with an optional explicit method.

    The method is only passed when set, so the provider default stays the default."""
    if method:
        return llm.with_structured_output(schema, method=method)
    return llm.with_structured_output(schema)


def make_chat_model(cfg: ModelConfig) -> BaseChatModel:
    if cfg.provider == "ollama":
        return init_chat_model(
            cfg.model,
            model_provider="ollama",
            base_url=cfg.base_url or OLLAMA_DEFAULT_URL,
            temperature=cfg.temperature,
            num_ctx=OLLAMA_NUM_CTX,
        )
    if cfg.provider == "openai_compat":
        if not cfg.api_key:
            raise ValueError("AGENTSCOPE_API_KEY is required for provider 'openai_compat'")
        return init_chat_model(
            cfg.model,
            model_provider="openai",
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            temperature=cfg.temperature,
            # Free tiers rate-limit (HTTP 429). Retry with backoff instead of failing the run.
            max_retries=HOSTED_MAX_RETRIES,
            timeout=HOSTED_TIMEOUT_S,
        )
    raise ValueError(f"unknown provider {cfg.provider!r}")
