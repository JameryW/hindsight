"""When an upstream is known to be failing, park calls instead of replaying them.

A retry loop bounds one call; the breaker bounds the whole process. Without it, every
queued task re-learns that the upstream is down and pays a full retry budget for it.
"""

import time
from datetime import UTC, datetime

import pytest

from hindsight_api.engine.llm_circuit import LLMCircuitBreaker
from hindsight_api.engine.llm_interface import ProviderRateLimitResetError


def test_stays_closed_below_the_threshold():
    breaker = LLMCircuitBreaker(failure_threshold=3, cooldown_seconds=60, max_cooldown_seconds=600)
    breaker.record_failure("anthropic", "claude")
    breaker.record_failure("anthropic", "claude")

    breaker.check("anthropic", "claude")  # no raise


def test_opens_at_the_threshold_and_defers():
    breaker = LLMCircuitBreaker(failure_threshold=2, cooldown_seconds=60, max_cooldown_seconds=600)
    breaker.record_failure("anthropic", "claude")
    breaker.record_failure("anthropic", "claude")

    with pytest.raises(ProviderRateLimitResetError) as raised:
        breaker.check("anthropic", "claude")

    assert raised.value.retry_at > datetime.now(UTC)


def test_success_closes_and_resets_the_count():
    breaker = LLMCircuitBreaker(failure_threshold=2, cooldown_seconds=60, max_cooldown_seconds=600)
    breaker.record_failure("anthropic", "claude")
    breaker.record_failure("anthropic", "claude")
    breaker.record_success("anthropic", "claude")

    breaker.check("anthropic", "claude")  # closed again

    # The next failure starts a fresh streak: one is below the threshold again.
    breaker.record_failure("anthropic", "claude")
    breaker.check("anthropic", "claude")


def test_window_expires_and_a_refailure_doubles_it():
    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_seconds=0.01, max_cooldown_seconds=0.05)
    breaker.record_failure("p", "m")
    with pytest.raises(ProviderRateLimitResetError):
        breaker.check("p", "m")

    time.sleep(0.02)
    breaker.check("p", "m")  # half-open: the next call is let through

    breaker.record_failure("p", "m")  # still failing: re-open with a longer window
    assert breaker.is_open("p", "m") is True


def test_state_is_per_provider_and_model():
    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_seconds=60, max_cooldown_seconds=600)
    breaker.record_failure("anthropic", "claude")

    with pytest.raises(ProviderRateLimitResetError):
        breaker.check("anthropic", "claude")
    breaker.check("anthropic", "other-model")
    breaker.check("openai", "claude")


def test_defaults_are_bounded():
    from hindsight_api.config import (
        DEFAULT_LLM_MAX_CONCURRENT,
        DEFAULT_LLM_MAX_RETRIES,
        DEFAULT_WORKER_MAX_SLOTS,
    )

    assert DEFAULT_LLM_MAX_CONCURRENT == 8
    assert DEFAULT_LLM_MAX_RETRIES == 2
    # Must stay above the default reservation sum (consolidation 2), or the
    # reservation validation rejects a configuration that used to be valid.
    assert DEFAULT_WORKER_MAX_SLOTS == 6


#: Classified transient by name, exactly like the SDK's ``RateLimitError``
#: (``remote_retry`` matches on the exception class name to stay SDK-import free).
_FakeRateLimitError = type("RateLimitError", (Exception,), {})


@pytest.mark.asyncio
async def test_wrapper_fails_fast_when_the_breaker_is_open(monkeypatch):
    from hindsight_api.engine import llm_wrapper

    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_seconds=60, max_cooldown_seconds=600)
    breaker.record_failure("mock", "local")
    monkeypatch.setattr(llm_wrapper, "_circuit_breaker", breaker)

    provider = llm_wrapper.LLMProvider(provider="mock", api_key="", base_url="", model="local", max_retries=0)

    with pytest.raises(ProviderRateLimitResetError):
        await provider.call(messages=[{"role": "user", "content": "x"}])


@pytest.mark.asyncio
async def test_wrapper_records_a_transient_failure(monkeypatch):
    from hindsight_api.engine import llm_wrapper

    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_seconds=60, max_cooldown_seconds=600)
    monkeypatch.setattr(llm_wrapper, "_circuit_breaker", breaker)

    provider = llm_wrapper.LLMProvider(provider="mock", api_key="", base_url="", model="local", max_retries=0)

    async def _raise(**kwargs):
        raise _FakeRateLimitError("429")

    monkeypatch.setattr(provider._provider_impl, "call", _raise)

    with pytest.raises(_FakeRateLimitError):
        await provider.call(messages=[{"role": "user", "content": "x"}])

    assert breaker.is_open("mock", "local") is True
