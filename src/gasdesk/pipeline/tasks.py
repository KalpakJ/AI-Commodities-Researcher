"""The work each scheduled step does, as plain functions so they can be tested without Dagster.

Each daily run re-fetches a short trailing window rather than only "yesterday": GIE and ENTSOG
revise recent days, the Open-Meteo archive lags by about 5 days, and a missed run is filled in by
the next one. Upserts make re-fetching idempotent.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Final

import httpx
import pandas as pd
from pydantic import BaseModel

from gasdesk import cli
from gasdesk.config import Settings
from gasdesk.ingest import audit, gie, prices
from gasdesk.ingest.quality import QualityIssue
from gasdesk.store import postgres
from gasdesk.store.arctic import TimeSeriesStore

log = logging.getLogger(__name__)

# Days re-fetched on each run, ending today.
LOOKBACK_DAYS: Final[dict[str, int]] = {
    "storage": 10,
    "lng": 10,
    "flows": 10,
    "weather": 14,
    "prices": 14,
    # The IMF monthly price is published about two months after the month it covers.
    "prices_monthly": 120,
}
MONTHLY_SERIES: Final[frozenset[prices.Series]] = frozenset({"imf"})
AUDIT_DAYS: Final = 90


class MissingConfig(RuntimeError):
    """A required setting (usually an API key) is not set. Retrying will not help."""


@dataclass(frozen=True)
class StepResult:
    """What a step did, for the run log."""

    rows: int
    start: date | None = None
    end: date | None = None
    notes: list[str] = field(default_factory=list)


def window(source: str, today: date) -> tuple[date, date]:
    return today - timedelta(days=LOOKBACK_DAYS[source]), today


@contextmanager
def _postgres_writer(settings: Settings) -> Iterator[cli.Writer]:
    conn = postgres.connect(settings.database_url)

    def write(rows: Sequence[BaseModel]) -> int:
        return postgres.upsert(conn, rows)

    try:
        yield write
    finally:
        conn.close()


def run_gie(dataset: gie.Dataset, settings: Settings, today: date) -> StepResult:
    if settings.gie_api_key is None:
        raise MissingConfig("GASDESK_GIE_API_KEY is not set (put it in .env)")
    source = "storage" if dataset == "agsi" else "lng"
    start, end = window(source, today)
    with (
        _postgres_writer(settings) as write,
        httpx.Client(timeout=cli.HTTP_TIMEOUT_SECONDS) as client,
    ):
        n = cli.ingest_gie(
            dataset,
            cli.DEFAULT_COUNTRIES[source],
            start,
            end,
            api_key=settings.gie_api_key.get_secret_value(),
            client=client,
            write=write,
            today=today,
        )
    return StepResult(n, start, end)


def run_weather(settings: Settings, today: date) -> StepResult:
    """Observed archive for the trailing window, then the latest forecast."""
    start, end = window("weather", today)
    countries = cli.DEFAULT_COUNTRIES["weather"]
    with (
        _postgres_writer(settings) as write,
        httpx.Client(timeout=cli.HTTP_TIMEOUT_SECONDS) as client,
    ):
        observed = cli.ingest_weather(
            countries, "observed", start, end, client=client, write=write, today=today
        )
        forecast = cli.ingest_weather(
            countries, "forecast", None, None, client=client, write=write, today=today
        )
    return StepResult(
        observed + forecast, start, end, [f"observed {observed}, forecast {forecast}"]
    )


def run_flows(settings: Settings, today: date) -> StepResult:
    start, end = window("flows", today)
    with (
        _postgres_writer(settings) as write,
        httpx.Client(timeout=cli.HTTP_TIMEOUT_SECONDS) as client,
    ):
        n = cli.ingest_flows(
            cli.DEFAULT_COUNTRIES["flows"], start, end, client=client, write=write, today=today
        )
    return StepResult(n, start, end)


def run_prices(settings: Settings, today: date) -> StepResult:
    """All price series whose API keys are set. Series without a key are skipped with a note."""
    start, end = window("prices", today)
    series: list[prices.Series] = []
    notes = []
    for s in prices.ALL_SERIES:
        missing = cli.price_keys_missing([s], settings)
        if missing:
            notes.append(f"skipped {s}: {', '.join(missing)} not set")
        else:
            series.append(s)
    if not series:
        raise MissingConfig("; ".join(notes))
    store = TimeSeriesStore(settings.arctic_uri)

    def write(symbol: str, df: pd.DataFrame) -> int:
        return store.upsert(prices.LIBRARY, symbol, df)

    eia = settings.eia_api_key.get_secret_value() if settings.eia_api_key else None
    fred = settings.fred_api_key.get_secret_value() if settings.fred_api_key else None
    daily = [s for s in series if s not in MONTHLY_SERIES]
    monthly = [s for s in series if s in MONTHLY_SERIES]
    n = 0
    with httpx.Client(timeout=cli.HTTP_TIMEOUT_SECONDS) as client:
        for batch, (b_start, b_end) in (
            (daily, (start, end)),
            (monthly, window("prices_monthly", today)),
        ):
            if batch:
                n += cli.ingest_prices(
                    batch,
                    b_start,
                    b_end,
                    eia_key=eia,
                    fred_key=fred,
                    client=client,
                    write=write,
                    today=today,
                )
    return StepResult(n, start, end, notes)


def run_audit(settings: Settings, today: date) -> tuple[str, list[QualityIssue]]:
    """The `gasdesk quality` audit over both stores. Returns the report and its issues."""
    start = today - timedelta(days=AUDIT_DAYS)
    parts = [audit.load_arctic(TimeSeriesStore(settings.arctic_uri), start)]
    with postgres.connect(settings.database_url) as conn:
        parts.append(audit.load_postgres(conn, start))
    statuses, issues = audit.run_audit(audit.merge(*parts), start, today)
    return audit.format_report(statuses, issues), issues
