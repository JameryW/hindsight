"""The claude-code provider runs one CLI subprocess per call — cap how many at once.

Each call (and each retry of one) is a whole ``claude`` agent runtime, so without a cap
N queued tasks mean N processes on the machine. During a quota outage every retry also
started a fresh one, which is how a single weekly limit became a process storm.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from hindsight_api.engine.llm_interface import ProviderRateLimitResetError


def _patch_config(monkeypatch, *, max_processes: int):
    """Point the provider's config reads at a stand-in with the fields it touches."""
    config = SimpleNamespace(llm_claude_code_settings=None, llm_claude_code_max_processes=max_processes)
    monkeypatch.setattr("hindsight_api.config.get_config", lambda: config)
    return config


def _reset_semaphore(monkeypatch):
    from hindsight_api.engine.providers import claude_code_llm as mod

    monkeypatch.setattr(mod, "_cli_semaphore_instance", None)
    return mod


def test_default_cli_cap_is_one(monkeypatch):
    _patch_config(monkeypatch, max_processes=1)
    mod = _reset_semaphore(monkeypatch)
    assert mod._cli_semaphore().capacity == 1


def test_cli_cap_is_configurable_and_shared(monkeypatch):
    _patch_config(monkeypatch, max_processes=3)
    mod = _reset_semaphore(monkeypatch)
    first = mod._cli_semaphore()
    assert first.capacity == 3
    assert mod._cli_semaphore() is first


def test_duration_reset_becomes_a_defer_signal(monkeypatch):
    mod = _reset_semaphore(monkeypatch)

    class _Message:
        result = "API Error: Request rejected (429) · OpenCode Go usage limit reached (weekly, resets in 4h 39m)"
        subtype = "error"

    error = mod._result_error(_Message())

    assert isinstance(error, ProviderRateLimitResetError)
    assert error.retry_at > datetime.now(UTC) + timedelta(hours=4)


@pytest.mark.asyncio
async def test_call_runs_under_the_cli_cap(monkeypatch):
    import claude_agent_sdk

    _patch_config(monkeypatch, max_processes=1)
    mod = _reset_semaphore(monkeypatch)

    class _Text:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Assistant:
        def __init__(self, content: list[Any]) -> None:
            self.content = content

    async def fake_query(prompt: str, options: Any):
        yield _Assistant([_Text("ok")])

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _Assistant)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _Text)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    class _CountingCap:
        entries = 0

        async def __aenter__(self):
            _CountingCap.entries += 1
            return self

        async def __aexit__(self, *exc_info: object) -> bool:
            return False

    monkeypatch.setattr(mod, "_cli_semaphore", lambda: _CountingCap())

    from hindsight_api.engine.providers.claude_code_llm import ClaudeCodeLLM

    provider = ClaudeCodeLLM(provider="claude-code", api_key="", base_url="", model="claude-haiku-4-5")
    result = await provider.call(
        messages=[{"role": "user", "content": "hi"}],
        scope="test",
        max_retries=0,
        initial_backoff=0,
    )

    assert result.content == "ok"
    assert _CountingCap.entries == 1
