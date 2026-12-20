"""The agent's data tools, free of MCP so the agent, the evals and tests can call them directly.

Every tool returns a `ToolResult`: `data` (typed rows) and `source` (one `Citation` per dataset
behind those rows). A citation names the dataset, the first and last date it covers, and a public
URL that reproduces exactly that range (no API key in it). The ingestion batches' own request
URLs stay in the stores for audit; one rebuilt URL per dataset keeps answers short and checkable.

When there is nothing to return a tool raises `NoData` with the stored range, so the agent can
refuse ("no source, no number") or retry with dates that exist. It never returns an empty table.

Units follow the stores: energy in TWh, prices in EUR/MWh (Henry Hub also in USD/MMBtu),
temperatures in C. Dates are gas days (06:00 to 06:00 CET) for storage, LNG and flows, local
calendar days for weather, and trade dates for prices.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from typing import Any, Final, Literal

import httpx
import pandas as pd
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from gasdesk.dashboard import storage as storage_maths
from gasdesk.ingest import entsog, gie, openmeteo, prices
from gasdesk.store import reports as reports_store
from gasdesk.store.arctic import TimeSeriesStore
from gasdesk.store.embeddings import Embedder

Conn = psycopg.Connection[tuple[object, ...]]

DEFAULT_DAYS: Final = 30  # window when no start date is given
MAX_DAYS: Final = 400  # longest window one call may return, to keep the agent's context small

AdjacentKind = entsog.AdjacentKind
WeatherKind = Literal["observed", "forecast"]
PriceSeries = Literal["ttf", "henry_hub", "imf"]


class NoData(LookupError):
    """Nothing stored for the request. The message says what is stored instead."""


class Citation(BaseModel):
    dataset: str = Field(description="Publisher and dataset, e.g. 'GIE AGSI+'.")
    first_date: date = Field(description="First date of the cited rows.")
    last_date: date = Field(description="Last date of the cited rows.")
    url: str = Field(description="Public URL that reproduces the cited rows (no API key).")


class ToolResult[RowT: BaseModel](BaseModel):
    data: list[RowT]
    source: list[Citation] = Field(description="Cite these for every number taken from data.")


class StoragePoint(BaseModel):
    gas_day: date
    gas_in_storage_twh: float | None
    full_pct: float | None
    working_gas_volume_twh: float | None
    injection_twh: float | None
    withdrawal_twh: float | None
    net_withdrawal_twh: float | None
    status: str | None = Field(description="GIE: C confirmed, E estimated, N no data.")


class StorageVsRange(BaseModel):
    gas_day: date
    full_pct: float
    gas_in_storage_twh: float | None
    previous_year_full_pct: float | None
    range_min_full_pct: float | None
    range_mean_full_pct: float | None
    range_max_full_pct: float | None
    vs_range_mean_pp: float | None = Field(
        description="Percentage points above (+) or below (-) the 5-year mean for this day."
    )


class LngPoint(BaseModel):
    gas_day: date
    send_out_twh: float | None
    inventory_twh: float | None
    dtrs_twh_per_day: float | None = Field(description="Declared total reference send-out.")
    status: str | None


class WeatherPoint(BaseModel):
    day: date
    kind: WeatherKind
    temperature_mean_c: float = Field(description="Population-weighted daily mean.")
    hdd_degree_days: float = Field(description="Eurostat HDD: 18 - T when T <= 15 C, else 0.")


class FlowPoint(BaseModel):
    gas_day: date
    adjacent_kind: str = Field(description="What is across the border point, e.g. lng.")
    entry_twh: float
    exit_twh: float
    net_entry_twh: float = Field(description="entry_twh - exit_twh; positive means inflow.")


class PricePoint(BaseModel):
    date: date
    price_eur_per_mwh: float | None
    price_usd_per_mmbtu: float | None = Field(description="Henry Hub and IMF only.")


# ---------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------


def window(start: date | None, end: date | None, today: date) -> tuple[date, date]:
    """Resolve optional dates: end defaults to today, start to DEFAULT_DAYS before end."""
    end = end or today
    start = start or end - timedelta(days=DEFAULT_DAYS - 1)
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if (end - start).days + 1 > MAX_DAYS:
        raise ValueError(f"{start}..{end} is longer than {MAX_DAYS} days; ask for a shorter range")
    return start, end


def country_code(value: str) -> str:
    code = value.strip().upper()
    if code == "UK":
        code = "GB"  # GIE and ENTSOG use GB
    if len(code) != 2 or not code.isalpha():
        raise ValueError(f"country must be a 2-letter code such as DE, or EU; got {value!r}")
    return code


def _float(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    return None if math.isnan(number) else number


def cite(
    days: Sequence[date], sources: Sequence[str], url_for: Callable[[date, date], str]
) -> list[Citation]:
    """One citation per dataset, spanning the days its rows cover, with a rebuilt URL."""
    spans: dict[str, tuple[date, date]] = {}
    for day, source in zip(days, sources, strict=True):
        first, last = spans.get(source, (day, day))
        spans[source] = (min(first, day), max(last, day))
    return [
        Citation(dataset=src, first_date=first, last_date=last, url=url_for(first, last))
        for src, (first, last) in spans.items()
    ]


def _query(conn: Conn, query: sql.Composed | str, params: Sequence[object]) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query if isinstance(query, sql.Composed) else query.encode(), params)
        return cur.fetchall()


def _stored_range(
    conn: Conn, table: str, day_col: str, where: str, params: Sequence[object]
) -> str:
    q = sql.SQL("SELECT min({d}) AS first, max({d}) AS last FROM {t} WHERE " + where).format(
        d=sql.Identifier(day_col), t=sql.Identifier(table)
    )
    row = _query(conn, q, params)[0]
    if row["first"] is None:
        return "nothing is stored for it"
    return f"stored: {row['first']} to {row['last']}"


def _no_data(what: str, start: date, end: date, stored: str) -> NoData:
    return NoData(f"no {what} between {start} and {end}; {stored}")


# ---------------------------------------------------------------------------------------------
# Postgres tools: storage, LNG, weather, flows
# ---------------------------------------------------------------------------------------------


def get_storage(
    conn: Conn, country: str, start: date | None, end: date | None, *, today: date
) -> ToolResult[StoragePoint]:
    """Daily gas storage for a country (or EU) from GIE AGSI+."""
    code = country_code(country)
    start, end = window(start, end, today)
    rows = _query(
        conn,
        "SELECT gas_day, gas_in_storage_twh, full_pct, working_gas_volume_twh, injection_twh, "
        "withdrawal_twh, net_withdrawal_twh, status, source FROM storage_daily "
        "WHERE country_code = %s AND gas_day BETWEEN %s AND %s ORDER BY gas_day",
        (code, start, end),
    )
    if not rows:
        stored = _stored_range(conn, "storage_daily", "gas_day", "country_code = %s", (code,))
        raise _no_data(f"storage data for {code}", start, end, stored)
    return ToolResult(
        data=[StoragePoint.model_validate(r) for r in rows],
        source=cite(
            [r["gas_day"] for r in rows],
            [r["source"] for r in rows],
            lambda a, b: gie.source_url("agsi", code, a, b),
        ),
    )


def get_storage_vs_five_year(
    conn: Conn, country: str, gas_day: date | None
) -> ToolResult[StorageVsRange]:
    """Storage fill on one gas day (default: latest stored) against the previous 5 years."""
    code = country_code(country)
    history = storage_maths.load_storage(conn, code)
    if history.empty:
        raise NoData(f"no storage data stored for {code}")
    latest = pd.Timestamp(history["gas_day"].iloc[-1]).date()
    day = gas_day or latest
    ranged = storage_maths.seasonal_range(history, day.year)
    match = ranged[ranged["gas_day"] == pd.Timestamp(day)]
    if match.empty or pd.isna(match["full_pct"].iloc[0]):
        first = pd.Timestamp(history["gas_day"].iloc[0]).date()
        raise NoData(f"no storage fill for {code} on {day}; stored: {first} to {latest}")
    row = match.iloc[0]
    mean = _float(row["range_mean_full_pct"])
    full = float(row["full_pct"])
    twh = history.loc[history["gas_day"] == pd.Timestamp(day), "gas_in_storage_twh"].iloc[0]
    point = StorageVsRange(
        gas_day=day,
        full_pct=full,
        gas_in_storage_twh=_float(twh),
        previous_year_full_pct=_float(row["previous_year_full_pct"]),
        range_min_full_pct=_float(row["range_min_full_pct"]),
        range_mean_full_pct=mean,
        range_max_full_pct=_float(row["range_max_full_pct"]),
        vs_range_mean_pp=None if mean is None else round(full - mean, 4),
    )
    used = history[
        (history["gas_day"] >= pd.Timestamp(day.year - storage_maths.RANGE_YEARS, 1, 1))
        & (history["gas_day"] <= pd.Timestamp(day))
    ]
    return ToolResult(
        data=[point],
        source=cite(
            [pd.Timestamp(d).date() for d in used["gas_day"]],
            [str(s) for s in used["source"]],
            lambda a, b: gie.source_url("agsi", code, a, b),
        ),
    )


def get_lng(
    conn: Conn, country: str, start: date | None, end: date | None, *, today: date
) -> ToolResult[LngPoint]:
    """Daily LNG terminal send-out and inventory for a country (or EU) from GIE ALSI."""
    code = country_code(country)
    start, end = window(start, end, today)
    rows = _query(
        conn,
        "SELECT gas_day, send_out_twh, inventory_twh, dtrs_twh_per_day, status, source "
        "FROM lng_daily WHERE country_code = %s AND gas_day BETWEEN %s AND %s ORDER BY gas_day",
        (code, start, end),
    )
    if not rows:
        stored = _stored_range(conn, "lng_daily", "gas_day", "country_code = %s", (code,))
        raise _no_data(f"LNG data for {code}", start, end, stored)
    return ToolResult(
        data=[LngPoint.model_validate(r) for r in rows],
        source=cite(
            [r["gas_day"] for r in rows],
            [r["source"] for r in rows],
            lambda a, b: gie.source_url("alsi", code, a, b),
        ),
    )


def weather_url(code: str, kind: WeatherKind, first: date, last: date) -> str:
    if kind == "observed":
        url, params = openmeteo.request(code, "observed", first, last)
    else:
        url, params = openmeteo.request(code, "forecast")
    return str(httpx.URL(url, params=params))


def get_weather(
    conn: Conn,
    country: str,
    start: date | None,
    end: date | None,
    kind: WeatherKind,
    *,
    today: date,
) -> ToolResult[WeatherPoint]:
    """Daily population-weighted temperature and heating degree days from Open-Meteo."""
    code = country_code(country)
    if code not in openmeteo.COUNTRY_CITIES:
        known = ", ".join(sorted(openmeteo.COUNTRY_CITIES))
        raise ValueError(f"no weather cities configured for {code}; pick one of {known}")
    if kind == "forecast" and end is None:
        end = today + timedelta(days=openmeteo.FORECAST_DAYS)
    start, end = window(start, end, today)
    rows = _query(
        conn,
        "SELECT day, kind, temperature_mean_c, hdd_degree_days, source FROM weather_daily "
        "WHERE country_code = %s AND kind = %s AND day BETWEEN %s AND %s ORDER BY day",
        (code, kind, start, end),
    )
    if not rows:
        stored = _stored_range(
            conn, "weather_daily", "day", "country_code = %s AND kind = %s", (code, kind)
        )
        raise _no_data(f"{kind} weather for {code}", start, end, stored)
    return ToolResult(
        data=[WeatherPoint.model_validate(r) for r in rows],
        source=cite(
            [r["day"] for r in rows],
            [r["source"] for r in rows],
            lambda a, b: weather_url(code, kind, a, b),
        ),
    )


def get_flows(
    conn: Conn,
    country: str,
    start: date | None,
    end: date | None,
    adjacent_kind: AdjacentKind | None,
    *,
    today: date,
) -> ToolResult[FlowPoint]:
    """Daily physical entry and exit flows for a country from ENTSOG, summed by the kind of
    system on the other side (cross-border transmission, LNG terminals, storage, ...)."""
    code = country_code(country)
    start, end = window(start, end, today)
    kind_filter = "" if adjacent_kind is None else " AND adjacent_kind = %s"
    params: list[object] = [code, start, end] + ([] if adjacent_kind is None else [adjacent_kind])
    rows = _query(
        conn,
        "SELECT gas_day, adjacent_kind, "
        "coalesce(sum(physical_flow_twh) FILTER (WHERE direction = 'entry'), 0) AS entry_twh, "
        "coalesce(sum(physical_flow_twh) FILTER (WHERE direction = 'exit'), 0) AS exit_twh, "
        "min(source) AS source FROM flows_daily "
        "WHERE country_code = %s AND gas_day BETWEEN %s AND %s" + kind_filter + " "
        "GROUP BY gas_day, adjacent_kind ORDER BY gas_day, adjacent_kind",
        params,
    )
    if not rows:
        stored = _stored_range(conn, "flows_daily", "gas_day", "country_code = %s", (code,))
        what = f"{adjacent_kind or ''} flow data for {code}".lstrip()
        raise _no_data(what, start, end, stored)
    data = [
        FlowPoint(
            gas_day=r["gas_day"],
            adjacent_kind=r["adjacent_kind"],
            entry_twh=float(r["entry_twh"]),
            exit_twh=float(r["exit_twh"]),
            net_entry_twh=round(float(r["entry_twh"]) - float(r["exit_twh"]), 6),
        )
        for r in rows
    ]
    return ToolResult(
        data=data,
        source=cite(
            [r["gas_day"] for r in rows],
            [r["source"] for r in rows],
            lambda a, b: entsog.source_url(code, a, b),
        ),
    )


# ---------------------------------------------------------------------------------------------
# ArcticDB tool: prices
# ---------------------------------------------------------------------------------------------

# Series -> (symbol, URL builder for the price data, FX dataset and URL builder if converted).
_FX_DAILY = f"FRED {prices.FRED_FX_DAILY} (USD per EUR, used to convert to EUR/MWh)"
_FX_MONTHLY = f"FRED {prices.FRED_FX_MONTHLY} (USD per EUR, monthly, used to convert to EUR/MWh)"


def _yahoo_url(first: date, last: date) -> str:
    url = prices.YAHOO_URL.format(ticker=prices.YAHOO_TTF_TICKER)
    return str(httpx.URL(url, params=prices.yahoo_params(first, last)))


def _eia_url(first: date, last: date) -> str:
    params = prices.eia_params(prices.EIA_HENRY_HUB_SERIES, first, last)
    return str(httpx.URL(prices.EIA_URL, params=params))


def _fred_url(series_id: str) -> Callable[[date, date], str]:
    def build(first: date, last: date) -> str:
        return str(httpx.URL(prices.FRED_URL, params=prices.fred_params(series_id, first, last)))

    return build


PRICE_SYMBOLS: Final[dict[PriceSeries, str]] = {
    "ttf": "ttf_front_month",
    "henry_hub": "henry_hub_spot",
    "imf": "eu_gas_imf_monthly",
}
_PRICE_URLS: Final[dict[PriceSeries, Callable[[date, date], str]]] = {
    "ttf": _yahoo_url,
    "henry_hub": _eia_url,
    "imf": _fred_url(prices.FRED_EU_GAS_MONTHLY),
}
_FX_CITATIONS: Final[dict[PriceSeries, tuple[str, Callable[[date, date], str]]]] = {
    "henry_hub": (_FX_DAILY, _fred_url(prices.FRED_FX_DAILY)),
    "imf": (_FX_MONTHLY, _fred_url(prices.FRED_FX_MONTHLY)),
}


def get_prices(
    store: TimeSeriesStore,
    series: PriceSeries,
    start: date | None,
    end: date | None,
    *,
    today: date,
) -> ToolResult[PricePoint]:
    """Daily gas prices from ArcticDB: TTF front month, Henry Hub spot, or the IMF monthly EU
    price (dated the 1st of each month)."""
    symbol = PRICE_SYMBOLS[series]
    start, end = window(start, end, today)
    if series == "imf":
        start = start.replace(day=1)  # monthly rows are dated the 1st
    if not store.has(prices.LIBRARY, symbol):
        raise NoData(f"no {series} prices stored (symbol {symbol} is missing)")
    df = store.read(prices.LIBRARY, symbol, start, end)
    if df.empty:
        full = store.read(prices.LIBRARY, symbol, columns=["source"])
        stored = (
            f"stored: {full.index[0].date()} to {full.index[-1].date()}"
            if not full.empty
            else "nothing is stored for it"
        )
        raise _no_data(f"{series} prices", start, end, stored)
    days = [pd.Timestamp(ts).date() for ts in df.index]
    usd = df["price_usd_per_mmbtu"] if "price_usd_per_mmbtu" in df.columns else None
    data = [
        PricePoint(
            date=day,
            price_eur_per_mwh=_float(df["price_eur_per_mwh"].iloc[i]),
            price_usd_per_mmbtu=None if usd is None else _float(usd.iloc[i]),
        )
        for i, day in enumerate(days)
    ]
    source = cite(days, [str(s) for s in df["source"]], _PRICE_URLS[series])
    if series in _FX_CITATIONS:
        converted = [d for d, p in zip(days, data, strict=True) if p.price_eur_per_mwh is not None]
        if converted:
            name, url_for = _FX_CITATIONS[series]
            source += cite(converted, [name] * len(converted), url_for)
    return ToolResult(data=data, source=source)


# ---------------------------------------------------------------------------------------------
# Report search (pgvector): GIE, ACER, ENTSOG and ENTSO-E reports and news
# ---------------------------------------------------------------------------------------------

MAX_PASSAGES: Final = 10
EARLIEST_REPORT: Final = date(2000, 1, 1)


class Passage(BaseModel):
    publisher: str = Field(description="GIE, ACER, ENTSOG, ENTSO-E, ...")
    title: str
    published_on: date
    page: int | None = Field(description="PDF page the passage is on; null for web pages.")
    text: str = Field(description="The passage, as published. Quote its figures with its source.")
    url: str


def search_reports(
    conn: Conn,
    embedder: Embedder,
    query: str,
    published_from: date | None,
    published_to: date | None,
    publisher: str | None,
    limit: int,
    *,
    today: date,
) -> ToolResult[Passage]:
    """The report passages that best match the query (meaning and keywords), newest first among
    equal matches. One citation per document: publisher and title, publication date, URL."""
    query = query.strip()
    if not query:
        raise ValueError("query is empty; say what to look for, e.g. 'LNG outage Norway'")
    start = published_from or EARLIEST_REPORT
    end = published_to or today
    if start > end:
        raise ValueError(f"published_from {start} is after published_to {end}")
    hits = reports_store.search(
        conn,
        query,
        embedder.embed_query(query),
        model=embedder.name,
        start=start,
        end=end,
        publisher=publisher or None,
        limit=max(1, min(limit, MAX_PASSAGES)),
        min_similarity=embedder.min_similarity,
    )
    if not hits:
        count, first, last = reports_store.stored_range(conn, embedder.name)
        stored = (
            f"{count} report(s) stored, published {first} to {last}"
            if count
            else "no reports are stored; run `gasdesk ingest reports`"
        )
        who = f" from {publisher}" if publisher else ""
        raise NoData(
            f"no report passages{who} published between {start} and {end} are about "
            f"{query!r}; {stored}. Say the reports do not cover it rather than guess."
        )
    data = [
        Passage(
            publisher=h.publisher,
            title=h.title,
            published_on=h.published_on,
            page=h.page,
            text=h.text,
            url=h.source_url,
        )
        for h in hits
    ]
    seen: dict[str, Citation] = {}
    for h in hits:
        seen.setdefault(
            h.source_url,
            Citation(
                dataset=f"{h.publisher}: {h.title}",
                first_date=h.published_on,
                last_date=h.published_on,
                url=h.source_url,
            ),
        )
    return ToolResult(data=data, source=list(seen.values()))
