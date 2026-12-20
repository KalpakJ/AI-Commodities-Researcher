from datetime import UTC, date, datetime

import httpx
import pytest

from gasdesk.ingest.common import gas_day_start_utc, get_json, parse_number


def test_gas_day_starts_0500_utc_in_winter() -> None:
    assert gas_day_start_utc(date(2026, 12, 16)) == datetime(2026, 12, 16, 5, tzinfo=UTC)


def test_gas_day_starts_0400_utc_in_summer() -> None:
    assert gas_day_start_utc(date(2026, 7, 1)) == datetime(2026, 7, 1, 4, tzinfo=UTC)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("176.4321", 176.4321),
        (12, 12.0),
        (1.5, 1.5),
        ("-", None),
        (".", None),
        ("", None),
        (None, None),
        ("1,234.5", 1234.5),
    ],
)
def test_parse_number(value: object, expected: float | None) -> None:
    assert parse_number(value) == expected


def test_get_json_retries_rate_limit(no_sleep: list[float]) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429)
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    body = get_json(client, "https://example.test/api", params={}, sleep=no_sleep.append)
    assert body == {"ok": True}
    assert len(calls) == 3
    assert no_sleep == [2.0, 4.0]


def test_get_json_gives_up(no_sleep: list[float]) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(httpx.HTTPStatusError):
        get_json(
            client, "https://example.test/api", params={}, max_attempts=2, sleep=no_sleep.append
        )


def test_get_json_does_not_retry_client_errors(no_sleep: list[float]) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(httpx.HTTPStatusError):
        get_json(client, "https://example.test/api", params={}, sleep=no_sleep.append)
    assert no_sleep == []
