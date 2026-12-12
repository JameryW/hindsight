"""A 429 that names when quota reopens defers the operation instead of retrying it.

``ProviderRateLimitResetError`` is the engine's defer signal (``DeferOperation``), so the
task is parked until the named instant. Replaying such a call cannot succeed, and doing
so for the length of a quota outage is what turned one weekly limit into thousands of
retries (and, on the claude-code provider, thousands of CLI subprocesses).
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from anthropic import RateLimitError

from hindsight_api.engine.llm_interface import ProviderRateLimitResetError


def _make_provider():
    with patch("anthropic.AsyncAnthropic") as mock_client_cls:
        mock_client_cls.return_value = MagicMock()
        from hindsight_api.engine.providers.anthropic_llm import AnthropicLLM

        provider = AnthropicLLM(provider="anthropic", api_key="fake-key", base_url="", model="claude-sonnet-4-5")
    provider._client = MagicMock()
    return provider


def _rate_limit_error(message: str, headers: dict[str, str] | None = None) -> RateLimitError:
    request = httpx.Request("POST", "http://127.0.0.1:3425/v1/messages")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return RateLimitError(message, response=response, body=None)


@pytest.mark.asyncio
async def test_long_reset_in_text_defers_without_a_retry():
    provider = _make_provider()
    provider._client.messages.create = AsyncMock(
        side_effect=_rate_limit_error("OpenCode Go usage limit reached (monthly, resets in 5d 16h)")
    )

    with pytest.raises(ProviderRateLimitResetError) as raised:
        await provider.call(
            messages=[{"role": "user", "content": "x"}],
            scope="test",
            max_retries=3,
            initial_backoff=0,
        )

    assert provider._client.messages.create.await_count == 1
    # Capped so a bogus far-future reset cannot park an operation for days.
    assert raised.value.retry_at <= datetime.now(UTC) + timedelta(hours=6)


@pytest.mark.asyncio
async def test_long_reset_in_headers_defers():
    provider = _make_provider()
    # Relative to now: a hard-coded reset date becomes "already past" as the clock moves on,
    # which silently turns this into the short-reset retry case.
    reset_at = (datetime.now(UTC) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    provider._client.messages.create = AsyncMock(
        side_effect=_rate_limit_error(
            "rate limited", headers={"anthropic-ratelimit-requests-reset": reset_at}
        )
    )

    with pytest.raises(ProviderRateLimitResetError):
        await provider.call(
            messages=[{"role": "user", "content": "x"}],
            scope="test",
            max_retries=3,
            initial_backoff=0,
        )

    assert provider._client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_short_reset_still_uses_the_retry_loop():
    # A reset 30s out is cheaper to sleep through than to defer a whole operation.
    provider = _make_provider()
    provider._client.messages.create = AsyncMock(
        side_effect=_rate_limit_error("rate limited", headers={"Retry-After": "30"})
    )

    with pytest.raises(RateLimitError):
        await provider.call(
            messages=[{"role": "user", "content": "x"}],
            scope="test",
            max_retries=1,
            initial_backoff=0,
        )

    assert provider._client.messages.create.await_count == 2
