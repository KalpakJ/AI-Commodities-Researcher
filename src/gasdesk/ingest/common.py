"""Shared ingestion helpers: gas-day time handling, HTTP retries, number parsing."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from datetime import time as dtime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

log = logging.getLogger(__name__)

# The European gas day runs 06:00 to 06:00 CET (CEST in summer), i.e. Brussels local time.
GAS_DAY_TZ = ZoneInfo("Europe/Brussels")
GAS_DAY_START = dtime(6, 0)

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def gas_day_start_utc(gas_day: date) -> datetime:
    """UTC timestamp at which a gas day starts (05:00Z in winter, 04:00Z in summer)."""
    return datetime.combine(gas_day, GAS_DAY_START, tzinfo=GAS_DAY_TZ).astimezone(UTC)


def utc_now() -> datetime:
    return datetime.now(UTC)


def parse_number(value: Any) -> float | None:
    """Parse an API number that may arrive as a number, a numeric string, '-', '' or null."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().replace(",", "")
    if text in {"", "-", ".", "n/a", "N/A"}:  # FRED uses "."
        return None
    return float(text)


def get_response(
    client: httpx.Client,
    url: str,
    *,
    params: Mapping[str, str | int] | None = None,
    headers: Mapping[str, str] | None = None,
    max_attempts: int = 5,
    backoff_seconds: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """GET a URL, retrying rate limits (429), 5xx errors and network errors. Raises on any
    other error status."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.get(url, params=params, headers=headers)
        except httpx.TransportError as exc:
            if attempt == max_attempts:
                raise
            log.warning("GET %s failed (%s), retry %d/%d", url, exc, attempt, max_attempts)
        else:
            if response.status_code not in RETRY_STATUS or attempt == max_attempts:
                response.raise_for_status()
                return response
            log.warning(
                "GET %s returned %d, retry %d/%d", url, response.status_code, attempt, max_attempts
            )
        sleep(backoff_seconds * 2 ** (attempt - 1))
    raise AssertionError("unreachable")  # pragma: no cover


def get_json(
    client: httpx.Client,
    url: str,
    *,
    params: Mapping[str, str | int],
    headers: Mapping[str, str] | None = None,
    max_attempts: int = 5,
    backoff_seconds: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """GET a JSON document, retrying rate limits (429), 5xx errors and network errors."""
    response = get_response(
        client,
        url,
        params=params,
        headers=headers,
        max_attempts=max_attempts,
        backoff_seconds=backoff_seconds,
        sleep=sleep,
    )
    return response.json()
