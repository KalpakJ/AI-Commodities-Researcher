"""Open-Meteo daily temperatures and heating degree days (HDD) by country. No API key needed.

- Observed: the historical archive API (ERA5 reanalysis), which lags real time by about 5 days.
  https://open-meteo.com/en/docs/historical-weather-api
- Forecast: the forecast API, which also returns recent past days (up to 92) and 16 days ahead.
  https://open-meteo.com/en/docs

A country's temperature is the population-weighted mean of a few large cities, a common proxy
for gas-heating demand. HDD use the Eurostat definition: 18 - Tmean when Tmean <= 15 C, else 0.
HDD are computed per city and then weighted, because the formula is not linear.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

from gasdesk.ingest.common import get_json, utc_now
from gasdesk.ingest.quality import QualityIssue, check_no_gaps, check_range, check_unique

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOURCE_NAME = "Open-Meteo"

Kind = Literal["observed", "forecast"]

HDD_BASE_C = 18.0
HDD_THRESHOLD_C = 15.0
ARCHIVE_LAG_DAYS = 5
MAX_PAST_DAYS = 92
FORECAST_DAYS = 16


@dataclass(frozen=True)
class City:
    name: str
    latitude: float
    longitude: float
    weight: float  # approximate metro population, millions


# Approximate metro populations (millions); only the relative weights matter.
COUNTRY_CITIES: dict[str, tuple[City, ...]] = {
    "DE": (
        City("Berlin", 52.52, 13.41, 4.5),
        City("Hamburg", 53.55, 9.99, 3.3),
        City("Munich", 48.14, 11.58, 2.9),
        City("Essen (Ruhr)", 51.46, 7.01, 5.1),
        City("Cologne", 50.94, 6.96, 3.6),
        City("Frankfurt", 50.11, 8.68, 2.7),
        City("Stuttgart", 48.78, 9.18, 2.8),
    ),
    "NL": (
        City("Amsterdam", 52.37, 4.90, 2.5),
        City("Rotterdam", 51.92, 4.48, 1.8),
        City("The Hague", 52.08, 4.30, 1.1),
        City("Utrecht", 52.09, 5.12, 0.9),
        City("Eindhoven", 51.44, 5.47, 0.8),
    ),
    "FR": (
        City("Paris", 48.86, 2.35, 12.3),
        City("Lyon", 45.76, 4.84, 2.3),
        City("Marseille", 43.30, 5.37, 1.9),
        City("Lille", 50.63, 3.06, 1.5),
        City("Toulouse", 43.60, 1.44, 1.5),
        City("Strasbourg", 48.57, 7.75, 0.8),
    ),
    "IT": (
        City("Milan", 45.46, 9.19, 4.3),
        City("Rome", 41.90, 12.50, 4.3),
        City("Naples", 40.85, 14.27, 3.1),
        City("Turin", 45.07, 7.69, 2.2),
        City("Bologna", 44.49, 11.34, 1.0),
        City("Venice", 45.44, 12.32, 0.9),
    ),
    "GB": (
        City("London", 51.51, -0.13, 9.6),
        City("Birmingham", 52.49, -1.89, 2.9),
        City("Manchester", 53.48, -2.24, 2.8),
        City("Leeds", 53.80, -1.55, 1.9),
        City("Glasgow", 55.86, -4.25, 1.8),
    ),
}


def hdd(temperature_mean_c: float) -> float:
    """Eurostat heating degree days for one day."""
    if temperature_mean_c > HDD_THRESHOLD_C:
        return 0.0
    return HDD_BASE_C - temperature_mean_c


class WeatherDay(BaseModel):
    """Population-weighted daily weather for a country. `day` is the local calendar day."""

    model_config = ConfigDict(frozen=True)

    country_code: str
    day: date
    kind: Kind
    temperature_mean_c: float
    hdd_degree_days: float
    cities_used: int
    source: str
    source_url: str
    ingested_at_utc: datetime


def _params(cities: Sequence[City]) -> dict[str, str | int]:
    return {
        "latitude": ",".join(f"{c.latitude:.2f}" for c in cities),
        "longitude": ",".join(f"{c.longitude:.2f}" for c in cities),
        "daily": "temperature_2m_mean",
        "timezone": "auto",
    }


def request(
    country: str, kind: Kind, start: date | None = None, end: date | None = None
) -> tuple[str, dict[str, str | int]]:
    """URL and query parameters for one country. Observed needs start and end."""
    params = _params(COUNTRY_CITIES[country.upper()])
    if kind == "observed":
        if start is None or end is None:
            raise ValueError("observed weather needs start and end dates")
        params |= {"start_date": start.isoformat(), "end_date": end.isoformat()}
        return ARCHIVE_URL, params
    params |= {"past_days": MAX_PAST_DAYS, "forecast_days": FORECAST_DAYS}
    return FORECAST_URL, params


def fetch(
    country: str,
    kind: Kind,
    start: date | None = None,
    end: date | None = None,
    *,
    client: httpx.Client,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch one response per city. Returns (responses, citable URL)."""
    url, params = request(country, kind, start, end)
    body = get_json(client, url, params=params, sleep=sleep)
    responses = body if isinstance(body, list) else [body]
    if len(responses) != len(COUNTRY_CITIES[country.upper()]):
        raise ValueError(f"expected one Open-Meteo response per city for {country}")
    return responses, str(httpx.URL(url, params=params))


def parse(
    responses: list[dict[str, Any]],
    country: str,
    kind: Kind,
    url: str,
    now: datetime | None = None,
) -> list[WeatherDay]:
    """Combine per-city daily means into one weighted row per day.

    A day is kept only if every city has a value (the archive's latest days are null).
    """
    now = now or utc_now()
    cities = COUNTRY_CITIES[country.upper()]
    per_day: dict[date, list[tuple[City, float]]] = {}
    for city, resp in zip(cities, responses, strict=True):
        daily = resp["daily"]
        for day_str, temp in zip(daily["time"], daily["temperature_2m_mean"], strict=True):
            if temp is not None:
                per_day.setdefault(date.fromisoformat(day_str), []).append((city, float(temp)))

    rows = []
    total_weight = sum(c.weight for c in cities)
    for day, values in sorted(per_day.items()):
        if len(values) < len(cities):
            continue
        rows.append(
            WeatherDay(
                country_code=country.upper(),
                day=day,
                kind=kind,
                temperature_mean_c=round(sum(c.weight * t for c, t in values) / total_weight, 3),
                hdd_degree_days=round(sum(c.weight * hdd(t) for c, t in values) / total_weight, 3),
                cities_used=len(values),
                source=SOURCE_NAME,
                source_url=url,
                ingested_at_utc=now,
            )
        )
    return rows


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split a long backfill into calendar-year requests."""
    chunks = []
    cursor = start
    while cursor <= end:
        chunk_end = min(date(cursor.year, 12, 31), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def check(
    rows: list[WeatherDay], start: date | None, end: date | None, today: date
) -> list[QualityIssue]:
    if not rows:
        return [QualityIssue("non_empty", "warning", "no complete weather days returned")]
    issues = check_unique(rows, lambda r: (r.country_code, r.day, r.kind))

    def label(r: WeatherDay) -> str:
        return f"{r.country_code} {r.day.isoformat()}"

    issues += check_range(rows, "temperature_mean_c", -40.0, 45.0, label)
    issues += check_range(rows, "hdd_degree_days", 0.0, 58.0, label)
    if start is not None and end is not None:
        last_expected = min(end, today - timedelta(days=ARCHIVE_LAG_DAYS + 2))
        if start <= last_expected:
            by_series: dict[str, set[date]] = {}
            for r in rows:
                by_series.setdefault(r.country_code, set()).add(r.day)
            issues += check_no_gaps(by_series, start, last_expected)
    return issues
