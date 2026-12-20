"""TTF and Henry Hub gas prices, plus the USD/EUR rate to put them in the same unit.

Prices go to the ArcticDB `prices` library, one symbol per series, all in EUR/MWh (Henry Hub also
keeps its native USD/MMBtu):

| Symbol | What | Source | Key |
| --- | --- | --- | --- |
| `ttf_front_month` | Dutch TTF front-month future, daily close | Yahoo Finance `TTF=F` | none |
| `henry_hub_spot` | Henry Hub spot, daily | EIA API v2, series RNGWHHD | EIA |
| `fx_usd_per_eur` | USD per EUR, daily noon buying rate | FRED DEXUSEU | FRED |
| `eu_gas_imf_monthly` | IMF "Natural gas, EU", monthly average | FRED PNGASEUUSDM | FRED |

Why these: there is no free official daily TTF feed. ICE Endex settlements are licensed. Yahoo's
`TTF=F` chart endpoint is free and daily but unofficial: it is a continuous front-month series,
so it jumps when the contract rolls, and it can have missing days. The IMF monthly series is
official and free, so the quality report uses it to cross-check the monthly mean of `TTF=F`.

Units: 1 MMBtu = 0.29307107 MWh, so EUR/MWh = USD/MMBtu / 0.29307107 / (USD per EUR).

Docs:
- EIA API v2: https://www.eia.gov/opendata/documentation.php
- FRED observations: https://fred.stlouisfed.org/docs/api/fred/series_observations.html
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from gasdesk.ingest.common import get_json, parse_number
from gasdesk.ingest.quality import QualityIssue
from gasdesk.store.arctic import INDEX_NAME, utc_day

log = logging.getLogger(__name__)

LIBRARY = "prices"
MWH_PER_MMBTU = 0.29307107

Series = Literal["ttf", "henry_hub", "fx", "imf"]
ALL_SERIES: tuple[Series, ...] = ("fx", "ttf", "henry_hub", "imf")

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
YAHOO_TTF_TICKER = "TTF=F"
# Yahoo rejects requests without a browser-like User-Agent.
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; gasdesk)"}

EIA_URL = "https://api.eia.gov/v2/natural-gas/pri/fut/data/"
EIA_HENRY_HUB_SERIES = "RNGWHHD"
EIA_PAGE_LENGTH = 5000

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_FX_DAILY = "DEXUSEU"
FRED_FX_MONTHLY = "EXUSEU"
FRED_EU_GAS_MONTHLY = "PNGASEUUSDM"

# How many days an FX rate may be carried forward over holidays to convert a price.
FX_FILL_DAYS = 5


@dataclass(frozen=True)
class Observation:
    day: date
    value: float


def usd_mmbtu_to_eur_mwh(price_usd_per_mmbtu: float, usd_per_eur: float) -> float:
    return price_usd_per_mmbtu / MWH_PER_MMBTU / usd_per_eur


def _frame(days: Sequence[date], columns: dict[str, Any]) -> pd.DataFrame:
    # tz="UTC" keeps an empty index tz-aware too (no rows in the window is a valid batch).
    index = pd.DatetimeIndex([utc_day(d) for d in days], tz="UTC", name=INDEX_NAME)
    df = pd.DataFrame(columns, index=index)
    return df.sort_index()


# ---------------------------------------------------------------------------------------------
# Yahoo Finance: TTF front month
# ---------------------------------------------------------------------------------------------


def yahoo_params(start: date, end: date) -> dict[str, str | int]:
    period1 = int(datetime.combine(start, datetime.min.time(), tzinfo=UTC).timestamp())
    period2 = int(datetime.combine(end + timedelta(days=1), datetime.min.time(), UTC).timestamp())
    return {"period1": period1, "period2": period2, "interval": "1d"}


def fetch_yahoo(
    ticker: str, start: date, end: date, *, client: httpx.Client, sleep: Callable[[float], None]
) -> tuple[dict[str, Any], str]:
    url = YAHOO_URL.format(ticker=ticker)
    params = yahoo_params(start, end)
    body = get_json(client, url, params=params, headers=YAHOO_HEADERS, sleep=sleep)
    chart = body.get("chart") if isinstance(body, dict) else None
    if not chart or chart.get("error") or not chart.get("result"):
        raise ValueError(f"unexpected Yahoo response for {ticker}: {str(body)[:200]}")
    return chart["result"][0], str(httpx.URL(url, params=params))


def parse_yahoo(result: dict[str, Any], today: date) -> tuple[list[Observation], str]:
    """Daily closes keyed by exchange-local trade date. Returns (observations, currency).

    Today's bar is dropped: it is a live intraday price, not a close.
    """
    meta = result.get("meta", {})
    tz = ZoneInfo(meta.get("exchangeTimezoneName") or "UTC")
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    by_day: dict[date, float] = {}
    for ts, close in zip(timestamps, closes, strict=True):
        value = parse_number(close)
        if value is None:
            continue
        day = datetime.fromtimestamp(int(ts), tz).date()
        if day >= today:
            continue
        by_day[day] = value  # a later bar for the same day wins
    observations = [Observation(d, v) for d, v in sorted(by_day.items())]
    return observations, str(meta.get("currency") or "")


def ttf_frame(observations: Sequence[Observation], url: str, now: datetime) -> pd.DataFrame:
    return _frame(
        [o.day for o in observations],
        {
            "price_eur_per_mwh": [o.value for o in observations],
            "source": "Yahoo Finance TTF=F (Dutch TTF front-month future, daily close)",
            "source_url": url,
            "ingested_at_utc": now,
        },
    )


# ---------------------------------------------------------------------------------------------
# EIA: Henry Hub spot
# ---------------------------------------------------------------------------------------------


def eia_params(series: str, start: date, end: date) -> dict[str, str | int]:
    return {
        "frequency": "daily",
        "data[0]": "value",
        "facets[series][]": series,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
    }


def fetch_eia(
    series: str,
    start: date,
    end: date,
    *,
    api_key: str,
    client: httpx.Client,
    sleep: Callable[[float], None],
) -> tuple[list[dict[str, Any]], str]:
    """All rows of one EIA series, following `offset` paging. Returns (rows, citable URL)."""
    params = eia_params(series, start, end)
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = {**params, "api_key": api_key, "offset": offset, "length": EIA_PAGE_LENGTH}
        body = get_json(client, EIA_URL, params=page, sleep=sleep)
        response = body.get("response") if isinstance(body, dict) else None
        if not isinstance(response, dict) or "data" not in response:
            raise ValueError(f"unexpected EIA response for {series}: {str(body)[:200]}")
        data = response["data"]
        rows.extend(data)
        total = int(response.get("total") or 0)
        offset += len(data)
        if not data or offset >= total:
            break
    return rows, str(httpx.URL(EIA_URL, params=params))


def parse_eia(rows: list[dict[str, Any]]) -> tuple[list[Observation], set[str]]:
    """Returns (observations, units seen). EIA sends values as numbers or strings."""
    units = {str(r.get("units")) for r in rows if r.get("units")}
    obs = []
    for r in rows:
        value = parse_number(r.get("value"))
        if value is not None:
            obs.append(Observation(date.fromisoformat(r["period"]), value))
    return sorted(obs, key=lambda o: o.day), units


# ---------------------------------------------------------------------------------------------
# FRED: FX and the IMF monthly EU gas price
# ---------------------------------------------------------------------------------------------


def fred_params(series_id: str, start: date, end: date) -> dict[str, str | int]:
    return {
        "series_id": series_id,
        "file_type": "json",
        "observation_start": start.isoformat(),
        "observation_end": end.isoformat(),
    }


def fetch_fred(
    series_id: str,
    start: date,
    end: date,
    *,
    api_key: str,
    client: httpx.Client,
    sleep: Callable[[float], None],
) -> tuple[list[dict[str, Any]], str]:
    params = fred_params(series_id, start, end)
    body = get_json(client, FRED_URL, params={**params, "api_key": api_key}, sleep=sleep)
    if not isinstance(body, dict) or "observations" not in body:
        raise ValueError(f"unexpected FRED response for {series_id}: {str(body)[:200]}")
    citable = f"https://fred.stlouisfed.org/series/{series_id}"
    return list(body["observations"]), citable


def parse_fred(observations: list[dict[str, Any]]) -> list[Observation]:
    """FRED marks missing values with '.'."""
    obs = []
    for o in observations:
        value = parse_number(o.get("value"))
        if value is not None:
            obs.append(Observation(date.fromisoformat(o["date"]), value))
    return sorted(obs, key=lambda o: o.day)


def fx_frame(observations: Sequence[Observation], url: str, now: datetime) -> pd.DataFrame:
    return _frame(
        [o.day for o in observations],
        {
            "rate_usd_per_eur": [o.value for o in observations],
            "source": f"FRED {FRED_FX_DAILY} (Federal Reserve H.10, USD per EUR)",
            "source_url": url,
            "ingested_at_utc": now,
        },
    )


def fx_on(fx: Sequence[Observation], days: Sequence[date]) -> list[float | None]:
    """USD per EUR for each day: that day's rate, else the latest within FX_FILL_DAYS before."""
    rates = sorted(fx, key=lambda o: o.day)
    out: list[float | None] = []
    i = -1
    for day in sorted(days):
        while i + 1 < len(rates) and rates[i + 1].day <= day:
            i += 1
        ok = i >= 0 and (day - rates[i].day).days <= FX_FILL_DAYS
        out.append(rates[i].value if ok else None)
    return out


def usd_series_frame(
    observations: Sequence[Observation],
    fx: Sequence[Observation],
    *,
    source: str,
    url: str,
    fx_url: str,
    now: datetime,
) -> pd.DataFrame:
    """A USD/MMBtu series with its EUR/MWh conversion and the FX rate used."""
    obs = sorted(observations, key=lambda o: o.day)
    rates = fx_on(fx, [o.day for o in obs])
    eur = [
        None if r is None else round(usd_mmbtu_to_eur_mwh(o.value, r), 4)
        for o, r in zip(obs, rates, strict=True)
    ]
    return _frame(
        [o.day for o in obs],
        {
            "price_usd_per_mmbtu": [o.value for o in obs],
            "price_eur_per_mwh": [float("nan") if v is None else v for v in eur],
            "fx_rate_usd_per_eur": [float("nan") if v is None else v for v in rates],
            "source": source,
            "source_url": url,
            "fx_source_url": fx_url,
            "ingested_at_utc": now,
        },
    )


def henry_hub_frame(
    observations: Sequence[Observation],
    fx: Sequence[Observation],
    url: str,
    fx_url: str,
    now: datetime,
) -> pd.DataFrame:
    return usd_series_frame(
        observations,
        fx,
        source=f"EIA {EIA_HENRY_HUB_SERIES} (Henry Hub natural gas spot price)",
        url=url,
        fx_url=fx_url,
        now=now,
    )


def imf_frame(
    observations: Sequence[Observation],
    fx_monthly: Sequence[Observation],
    url: str,
    fx_url: str,
    now: datetime,
) -> pd.DataFrame:
    # Monthly observations are dated the 1st, as are FRED's monthly FX averages.
    return usd_series_frame(
        observations,
        fx_monthly,
        source=f"FRED {FRED_EU_GAS_MONTHLY} (IMF global price of natural gas, EU, monthly)",
        url=url,
        fx_url=fx_url,
        now=now,
    )


# ---------------------------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------------------------

# Plausible ranges, in stored units. Outside these, the batch is rejected (likely a unit error).
PRICE_RANGES: dict[str, tuple[str, float, float]] = {
    "ttf_front_month": ("price_eur_per_mwh", 1.0, 500.0),
    "henry_hub_spot": ("price_usd_per_mmbtu", -5.0, 60.0),
    "eu_gas_imf_monthly": ("price_usd_per_mmbtu", 0.5, 150.0),
    "fx_usd_per_eur": ("rate_usd_per_eur", 0.5, 2.0),
}
# A day-on-day move larger than this is logged (TTF=F also jumps on contract rolls).
MAX_DAILY_MOVE_PCT = 35.0
# Prices trade on weekdays; holidays show up as gap warnings.
MAX_LAG_BUSINESS_DAYS = 4


def business_days(start: date, end: date) -> list[date]:
    return [d.date() for d in pd.bdate_range(start, end)]


def check_prices(
    symbol: str,
    df: pd.DataFrame,
    start: date,
    end: date,
    today: date,
    *,
    monthly: bool = False,
) -> list[QualityIssue]:
    """Range, jump, gap and freshness checks on a price frame before it is stored."""
    if df.empty:
        return [QualityIssue("non_empty", "warning", f"{symbol}: no rows for {start}..{end}")]
    column, lo, hi = PRICE_RANGES[symbol]
    issues: list[QualityIssue] = []
    values = df[column]
    bad = values[(values < lo) | (values > hi)]
    if not bad.empty:
        sample = ", ".join(f"{str(i)[:10]}={v}" for i, v in bad.head(5).items())
        issues.append(
            QualityIssue(
                f"range:{column}",
                "error",
                f"{symbol}: {len(bad)} value(s) outside [{lo}, {hi}] (unit error?): {sample}",
            )
        )
    if "price_eur_per_mwh" in df.columns and column != "price_eur_per_mwh":
        unconverted = int(df["price_eur_per_mwh"].isna().sum())
        if unconverted:
            issues.append(
                QualityIssue(
                    "fx_coverage",
                    "warning",
                    f"{symbol}: {unconverted} row(s) without an FX rate, EUR/MWh left empty",
                )
            )
    if not monthly:
        moves = values.pct_change().abs() * 100
        jumps = moves[moves > MAX_DAILY_MOVE_PCT]
        if not jumps.empty:
            sample = ", ".join(f"{str(i)[:10]} {v:.0f}%" for i, v in jumps.head(5).items())
            issues.append(
                QualityIssue(
                    "daily_move",
                    "warning",
                    f"{symbol}: {len(jumps)} move(s) over {MAX_DAILY_MOVE_PCT}%: {sample}",
                )
            )
        have = {ts.date() for ts in df.index}
        last_expected = min(end, today - timedelta(days=MAX_LAG_BUSINESS_DAYS + 2))
        missing = [d for d in business_days(start, last_expected) if d not in have]
        if missing:
            issues.append(
                QualityIssue(
                    "no_gaps",
                    "warning",
                    f"{symbol}: {len(missing)} missing weekday(s) (holidays?), "
                    f"first {missing[0].isoformat()}",
                )
            )
        if (today - end).days <= MAX_LAG_BUSINESS_DAYS:
            latest = max(have)
            lag = len(business_days(latest, today)) - 1
            if lag > MAX_LAG_BUSINESS_DAYS:
                issues.append(
                    QualityIssue(
                        "fresh",
                        "warning",
                        f"{symbol}: latest day {latest.isoformat()} is {lag} weekdays old",
                    )
                )
    return issues


def check_currency(currency: str, expected: str, symbol: str) -> list[QualityIssue]:
    if currency != expected:
        return [
            QualityIssue(
                "unit",
                "error",
                f"{symbol}: source quotes in {currency or 'unknown'}, expected {expected}",
            )
        ]
    return []


def check_eia_units(units: set[str], symbol: str) -> list[QualityIssue]:
    if units and {u.upper() for u in units} != {"$/MMBTU"}:
        return [QualityIssue("unit", "error", f"{symbol}: EIA units {sorted(units)}, want $/MMBTU")]
    return []
