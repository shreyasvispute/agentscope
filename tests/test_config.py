import pytest

from agentscope.config import ModelConfig


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        ModelConfig(provider="bedrock", model="x")


def test_empty_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="model name is empty"):
        ModelConfig(provider="ollama", model="")


def test_defaults_are_free_and_local(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("AGENTSCOPE_PROVIDER", "AGENTSCOPE_MODEL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    cfg = ModelConfig.from_env()
    assert cfg.provider == "ollama"
    assert cfg.label == "ollama:qwen2.5:14b"


def test_openai_compat_reads_base_url_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTSCOPE_PROVIDER", "openai_compat")
    monkeypatch.setenv("AGENTSCOPE_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("AGENTSCOPE_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("AGENTSCOPE_API_KEY", "k")
    cfg = ModelConfig.from_env()
    assert cfg.base_url == "https://api.groq.com/openai/v1"
    assert cfg.api_key == "k"


def test_structured_method_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTSCOPE_STRUCTURED_METHOD", raising=False)
    assert ModelConfig.from_env().structured_method is None
    monkeypatch.setenv("AGENTSCOPE_STRUCTURED_METHOD", "function_calling")
    assert ModelConfig.from_env().structured_method == "function_calling"


def test_judge_structured_method_is_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTSCOPE_JUDGE_MODEL", "j")
    monkeypatch.setenv("AGENTSCOPE_STRUCTURED_METHOD", "function_calling")
    monkeypatch.delenv("AGENTSCOPE_JUDGE_STRUCTURED_METHOD", raising=False)
    assert ModelConfig.judge_from_env().structured_method is None


def test_judge_falls_back_to_main_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTSCOPE_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("AGENTSCOPE_MODEL", "qwen2.5:14b")
    assert ModelConfig.judge_from_env().model == "qwen2.5:14b"
