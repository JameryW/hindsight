"""A quota message that names a duration must become an instant, not stay unparsed.

The engine waits out a limit only when the provider can say *when* it reopens
(``ProviderRateLimitResetError`` -> ``DeferOperation``). The CLI's wall-clock form was
understood; the "resets in 4h 39m" form a gateway replies with was not, so a quota
outage burned the retry budget on both providers.
"""

from datetime import UTC, datetime, timedelta

from hindsight_api.engine.rate_limit_reset import reset_at_from_headers, reset_at_from_text

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def test_text_duration_hours_and_minutes():
    assert reset_at_from_text("OpenCode Go usage limit reached (weekly, resets in 4h 39m).", NOW) == NOW + timedelta(
        hours=4, minutes=39
    )


def test_text_duration_days():
    assert reset_at_from_text("usage limit reached (monthly, resets in 5d 16h)", NOW) == NOW + timedelta(
        days=5, hours=16
    )


def test_text_duration_long_units():
    assert reset_at_from_text("quota exhausted; resets in 2 hours 30 minutes", NOW) == NOW + timedelta(
        hours=2, minutes=30
    )


def test_text_retry_after_without_a_unit_is_seconds():
    assert reset_at_from_text("too many requests, retry after 120", NOW) == NOW + timedelta(seconds=120)


def test_text_needs_an_actual_reset():
    # A concurrency 429 names no time; it stays retryable.
    assert reset_at_from_text("Please send fewer requests in parallel and retry when a slot is free", NOW) is None
    assert reset_at_from_text("", NOW) is None


def test_headers_retry_after_seconds():
    assert reset_at_from_headers({"Retry-After": "3600"}, NOW) == NOW + timedelta(seconds=3600)


def test_headers_retry_after_http_date():
    assert reset_at_from_headers({"retry-after": "Wed, 30 Nov 2026 14:00:00 GMT"}, NOW) == datetime(
        2026, 11, 30, 14, 0, tzinfo=UTC
    )


def test_headers_anthropic_iso_reset():
    headers = {"anthropic-ratelimit-tokens-reset": "2026-12-05T03:55:05Z"}
    assert reset_at_from_headers(headers, NOW) == datetime(2026, 12, 5, 3, 55, 5, tzinfo=UTC)


def test_headers_openai_compact_duration():
    assert reset_at_from_headers({"x-ratelimit-reset-requests": "1h2m3s"}, NOW) == NOW + timedelta(
        hours=1, minutes=2, seconds=3
    )


def test_headers_without_a_reset():
    assert reset_at_from_headers({"content-type": "application/json"}, NOW) is None
    assert reset_at_from_headers(None, NOW) is None
