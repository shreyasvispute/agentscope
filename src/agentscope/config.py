"""Runtime configuration, read from environment variables.

All model access goes through ModelConfig so the rest of the code never names a vendor.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("AGENTSCOPE_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("AGENTSCOPE_RESULTS_DIR", ROOT / "results"))

SUPPORTED_PROVIDERS = ("ollama", "openai_compat")


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    # How the model returns schema-shaped output. None keeps the provider default. Some local
    # models (qwen3.5 on Ollama 0.40) reject the default with HTTP 501 and need "function_calling".
    structured_method: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"unknown provider {self.provider!r}; expected one of {SUPPORTED_PROVIDERS}"
            )
        if not self.model:
            raise ValueError("model name is empty; set AGENTSCOPE_MODEL")

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @classmethod
    def from_env(cls, prefix: str = "AGENTSCOPE") -> ModelConfig:
        env = os.environ
        provider = env.get(f"{prefix}_PROVIDER", "ollama")
        model = env.get(f"{prefix}_MODEL", "qwen2.5:14b")
        if provider == "ollama":
            base_url = env.get("OLLAMA_BASE_URL") or env.get(f"{prefix}_BASE_URL")
        else:
            base_url = env.get(f"{prefix}_BASE_URL")
        return cls(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=env.get(f"{prefix}_API_KEY"),
            structured_method=env.get(f"{prefix}_STRUCTURED_METHOD") or None,
        )

    @classmethod
    def judge_from_env(cls) -> ModelConfig:
        """Judge model: AGENTSCOPE_JUDGE_* if set, else the main model."""
        if os.environ.get("AGENTSCOPE_JUDGE_MODEL"):
            base = cls.from_env()
            return cls(
                provider=os.environ.get("AGENTSCOPE_JUDGE_PROVIDER", base.provider),
                model=os.environ["AGENTSCOPE_JUDGE_MODEL"],
                base_url=os.environ.get("AGENTSCOPE_JUDGE_BASE_URL", base.base_url),
                api_key=os.environ.get("AGENTSCOPE_JUDGE_API_KEY", base.api_key),
                structured_method=os.environ.get("AGENTSCOPE_JUDGE_STRUCTURED_METHOD") or None,
            )
        return cls.from_env()
