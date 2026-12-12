"""A per-(provider, model) breaker over consecutive transient upstream failures.

A retry loop bounds one call; it does not stop the next call — or the next task — from
re-learning that the upstream is down. During a quota outage or a flapping gateway that
means every call pays its full retry budget, every queued operation starts a fresh one,
and the backlog grows while the provider is already refusing everything.

After ``failure_threshold`` consecutive transient failures (429, 5xx, connection
failure, timeout) the breaker opens for a cooldown. While it is open every call fails
fast with ``ProviderRateLimitResetError``, which the engine already turns into
``DeferOperation(exec_date=...)``: the task is parked instead of replayed. The first
call after the cooldown is let through (half-open); a success closes the breaker, a
failure re-opens it with a doubled window up to ``max_cooldown_seconds``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from .llm_interface import ProviderRateLimitResetError

__all__ = ["LLMCircuitBreaker"]


@dataclass
class _BreakerState:
    """One (provider, model) breaker's counters."""

    failures: int = 0
    cooldown: float = 0.0
    #: ``time.monotonic()`` instant the current window ends; 0 when closed.
    open_until: float = 0.0


class LLMCircuitBreaker:
    """Open a cooling window after repeated transient failures of one upstream.

    The state is keyed by ``(provider, model)`` because a chain can mix members: one
    dead endpoint must not park the calls that would fail over to a healthy one.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        cooldown_seconds: float = 60.0,
        max_cooldown_seconds: float = 900.0,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown = max(0.0, cooldown_seconds)
        self._max_cooldown = max(self._cooldown, max_cooldown_seconds)
        self._states: dict[tuple[str, str], _BreakerState] = {}
        self._lock = threading.Lock()

    def check(self, provider: str, model: str) -> None:
        """Raise when this upstream is cooling down, so the caller defers instead of calling."""
        with self._lock:
            state = self._states.get((provider, model))
            if state is None or not state.open_until:
                return
            remaining = state.open_until - time.monotonic()
            if remaining <= 0:
                # Half-open: let the next call try. Success closes the breaker, failure
                # re-opens it with a longer window.
                return
            raise ProviderRateLimitResetError(
                retry_at=datetime.now(UTC) + timedelta(seconds=remaining),
                message=(
                    f"{provider}/{model} circuit open after {state.failures} consecutive transient failures; "
                    f"retrying in {remaining:.0f}s"
                ),
            )

    def record_success(self, provider: str, model: str) -> None:
        """A call got through: forget the failures, and the next window starts small again."""
        with self._lock:
            self._states.pop((provider, model), None)

    def record_failure(self, provider: str, model: str) -> None:
        """Count one failed attempt; open (or re-open wider) once the threshold is reached."""
        with self._lock:
            state = self._states.setdefault((provider, model), _BreakerState())
            state.failures += 1
            if state.failures < self._failure_threshold:
                return
            state.cooldown = min(max(state.cooldown * 2, self._cooldown), self._max_cooldown)
            state.open_until = time.monotonic() + state.cooldown

    def is_open(self, provider: str, model: str) -> bool:
        """Whether a call right now would be refused. For health endpoints and tests."""
        try:
            self.check(provider, model)
        except ProviderRateLimitResetError:
            return True
        return False
