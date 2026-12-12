"""Read "when the quota reopens" out of an upstream rate-limit response.

Hindsight already knows how to wait: ``ProviderRateLimitResetError`` becomes
``DeferOperation(exec_date=...)`` in the engine, so a task is parked until the named
instant instead of replaying a request that cannot succeed yet. What was missing is the
*parse* on the plain-HTTP providers. A 429 whose body says ``usage limit reached ...
resets in 4h 39m`` names a duration, not a wall-clock time, so every attempt looked
retryable and a single quota outage burned the whole retry budget on every call.

Two shapes are accepted, because the same limit arrives both ways:

* headers — ``Retry-After`` (seconds or an HTTP date), ``anthropic-ratelimit-*-reset``
  (ISO 8601), ``x-ratelimit-reset-requests``/``-tokens`` (``1h2m3s``);
* text — ``resets in 4h 39m``, ``resets in 5d 16h``, ``retry after 120 seconds``.

The Claude Code CLI's wall-clock form ("resets 12:20am (UTC)") stays in
``claude_code_llm._limit_reset_at``; this module covers the duration form, which that
regex does not match (issue: quota outages retried for hours without a reset parse).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

__all__ = ["reset_at_from_headers", "reset_at_from_text"]

#: A unit suffix, spelled short or long: ``4h``, ``39m``, ``2 days``, ``30 seconds``.
_UNIT = r"(d(?:ays?)?|h(?:ours?|rs?)?|m(?:in(?:utes?)?|ins?)?|s(?:ec(?:onds?)?)?)"
#: One ``<number><unit>`` pair inside a duration.
_VALUE = re.compile(r"(\d+(?:\.\d+)?)\s*" + _UNIT, re.IGNORECASE)
#: The clause that introduces a duration; the text after it is tokenised by ``_VALUE``
#: so "4h 39m" and "5 days 16 hours" parse the same way.
_RESET_IN = re.compile(r"\breset(?:s|ting)?\s+in\s+", re.IGNORECASE)
#: Characters of text after "resets in" that may hold the duration, wide enough for
#: "5 days 16 hours" and narrow enough not to swallow the rest of a sentence.
_RESET_IN_WINDOW = 40
#: ``retry after 120`` / ``retry-after: 120 seconds`` without a duration unit.
_RETRY_AFTER = re.compile(r"\bretry[\s-]*after[:\s]+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
#: Header names Anthropic and OpenAI-compatible gateways use for "when the window resets".
_ISO_RESET_HEADERS = (
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-tokens-reset",
    "anthropic-ratelimit-input-tokens-reset",
    "anthropic-ratelimit-output-tokens-reset",
)
#: OpenAI-style reset headers carry a compact duration (``1h2m3s``), not an instant.
_COMPACT_RESET_HEADERS = ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")

_SECONDS_PER_UNIT = {"d": 86_400.0, "h": 3_600.0, "m": 60.0, "s": 1.0}


def _seconds_from_duration(text: str) -> float | None:
    """Total seconds named by the ``<n><unit>`` pairs in ``text``, or None if there are none."""
    total = 0.0
    found = False
    for value, unit in _VALUE.findall(text):
        total += float(value) * _SECONDS_PER_UNIT[unit[0].lower()]
        found = True
    return total if found else None


def _parse_iso(value: str) -> datetime | None:
    """Parse an ISO 8601 instant (``Z`` included); None when it is not one."""
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _parse_http_date(value: str) -> datetime | None:
    """Parse an ``HTTP-date`` (the other legal ``Retry-After`` form); None otherwise."""
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _retry_after_instant(value: str, now: datetime) -> datetime | None:
    """``Retry-After`` as an instant: delta-seconds or an HTTP date."""
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        return _parse_http_date(text)
    return now + timedelta(seconds=seconds) if seconds > 0 else None


def reset_at_from_text(text: str, now: datetime | None = None) -> datetime | None:
    """When the limit named in ``text`` reopens, or None if it names no time.

    Only the duration form is handled here; a wall-clock form is the CLI's own shape and
    is parsed by ``claude_code_llm._limit_reset_at``.
    """
    if not text:
        return None
    now = now or datetime.now(UTC)
    match = _RESET_IN.search(text)
    seconds = _seconds_from_duration(text[match.end() : match.end() + _RESET_IN_WINDOW]) if match else None
    if seconds is None and (retry_after := _RETRY_AFTER.search(text)) is not None:
        seconds = float(retry_after.group(1))
    if not seconds:
        return None
    return now + timedelta(seconds=seconds)


def reset_at_from_headers(headers: Mapping[str, Any] | None, now: datetime | None = None) -> datetime | None:
    """When the rate-limit window reopens, from the response headers, or None.

    Header names are matched case-insensitively because plain ``dict`` responses (tests,
    proxies) do not normalise them the way ``httpx.Headers`` does.
    """
    if not headers:
        return None
    now = now or datetime.now(UTC)
    lowered = {str(key).lower(): str(value) for key, value in dict(headers).items()}

    retry_after = lowered.get("retry-after")
    if retry_after:
        instant = _retry_after_instant(retry_after, now)
        if instant is not None:
            return instant

    for name in _ISO_RESET_HEADERS:
        instant = _parse_iso(lowered.get(name, ""))
        if instant is not None:
            return instant

    for name in _COMPACT_RESET_HEADERS:
        seconds = _seconds_from_duration(lowered.get(name, ""))
        if seconds:
            return now + timedelta(seconds=seconds)
    return None
