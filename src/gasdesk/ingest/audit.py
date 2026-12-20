"""Cross-source data-quality audit over what is already stored: `gasdesk quality`.

The per-batch checks in each ingest module guard one fetch. This audit looks at the stores as a
whole, across sources, and answers "can the agent trust what it will read?":

- stale: the newest row of each series against that source's normal publication lag
- gaps: missing days (or weekdays, for prices) inside the audit window
- units: plausible value ranges per unit, and a unit suffix on every numeric column name
- nulls: series that are mostly empty
- cross-source: sources that measure related things should roughly agree
  - TTF=F monthly mean vs the IMF monthly EU gas price (both EUR/MWh)
  - GIE ALSI LNG send-out vs ENTSOG entries from LNG terminals, by country
  - GIE AGSI+ net withdrawal vs ENTSOG net flow from storage, by country

Cross-source gaps are warnings, not errors: the sources define things slightly differently (ALSI
counts terminals, ENTSOG counts grid entry points), so only large differences are flagged.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import pandas as pd
import psycopg
from psycopg import sql

from gasdesk.ingest.quality import QualityIssue
from gasdesk.store.arctic import TimeSeriesStore, unit_of

Cadence = Literal["daily", "weekday", "monthly"]


@dataclass(frozen=True)
class SeriesSpec:
    """How one stored series is expected to behave."""

    family: str  # table or library/symbol, e.g. storage_daily, prices/ttf_front_month
    column: str
    cadence: Cadence
    max_lag_days: int  # normal publication lag, in calendar days
    lo: float | None = None
    hi: float | None = None


# Family -> (columns to audit, cadence, lag, {column: (lo, hi)}).
SPECS: dict[str, SeriesSpec] = {
    s.family + ":" + s.column: s
    for s in (
        SeriesSpec("storage_daily", "gas_in_storage_twh", "daily", 3, 0.0, 1200.0),
        SeriesSpec("storage_daily", "full_pct", "daily", 3, 0.0, 105.0),
        SeriesSpec("lng_daily", "send_out_twh", "daily", 3, 0.0, 6.0),
        SeriesSpec("weather_daily", "hdd_degree_days", "daily", 7, 0.0, 58.0),
        SeriesSpec("flows_daily", "physical_flow_twh", "daily", 3, 0.0, 20.0),
        SeriesSpec("prices/ttf_front_month", "price_eur_per_mwh", "weekday", 4, 1.0, 500.0),
        SeriesSpec("prices/henry_hub_spot", "price_usd_per_mmbtu", "weekday", 7, -5.0, 60.0),
        SeriesSpec("prices/fx_usd_per_eur", "rate_usd_per_eur", "weekday", 7, 0.5, 2.0),
        SeriesSpec("prices/eu_gas_imf_monthly", "price_usd_per_mmbtu", "monthly", 75, 0.5, 150.0),
    )
}

# Integer counts and other unitless numeric columns that are allowed without a unit suffix.
UNITLESS_COLUMNS = frozenset({"cities_used"})

MAX_NULL_SHARE = 0.10
TTF_VS_IMF_TOLERANCE_PCT = 15.0
LNG_TOLERANCE_PCT = 30.0
STORAGE_TOLERANCE_PCT = 30.0


@dataclass(frozen=True)
class SeriesStatus:
    name: str
    rows: int
    first: date | None
    latest: date | None
    lag_days: int | None


def _days(series: pd.Series) -> list[date]:
    return sorted({pd.Timestamp(i).date() for i in series.index})


def expected_dates(cadence: Cadence, start: date, end: date) -> list[date]:
    if start > end:
        return []
    if cadence == "weekday":
        return [d.date() for d in pd.bdate_range(start, end)]
    if cadence == "monthly":
        return [d.date() for d in pd.date_range(start.replace(day=1), end, freq="MS")]
    return [start + timedelta(days=n) for n in range((end - start).days + 1)]


def audit_series(
    name: str, spec: SeriesSpec, series: pd.Series, start: date, today: date
) -> tuple[SeriesStatus, list[QualityIssue]]:
    """Staleness, gaps, ranges and nulls for one series indexed by date."""
    days = _days(series)
    latest = days[-1] if days else None
    lag = (today - latest).days if latest else None
    status = SeriesStatus(name, len(series), days[0] if days else None, latest, lag)
    if latest is None:
        return status, [QualityIssue("stale", "error", f"{name}: no rows")]
    issues: list[QualityIssue] = []
    lag = (today - latest).days
    if lag > spec.max_lag_days:
        severity: Literal["error", "warning"] = (
            "error" if lag > 2 * spec.max_lag_days else "warning"
        )
        message = f"{name}: latest {latest}, {lag} days old (normal lag {spec.max_lag_days})"
        issues.append(QualityIssue("stale", severity, message))
    window_start = max(start, days[0])
    window_end = min(latest, today - timedelta(days=spec.max_lag_days))
    have = set(days)
    missing = [d for d in expected_dates(spec.cadence, window_start, window_end) if d not in have]
    if missing:
        what = "weekday(s)" if spec.cadence == "weekday" else "period(s)"
        issues.append(
            QualityIssue(
                "gaps",
                "warning",
                f"{name}: {len(missing)} missing {what} since {window_start}, "
                f"first {missing[0]}, last {missing[-1]}",
            )
        )
    values = pd.to_numeric(series, errors="coerce")
    nulls = float(values.isna().mean()) if len(values) else 0.0
    if nulls > MAX_NULL_SHARE:
        issues.append(QualityIssue("nulls", "warning", f"{name}: {nulls:.0%} of values are empty"))
    present = values.dropna()
    lo = spec.lo if spec.lo is not None else float("-inf")
    hi = spec.hi if spec.hi is not None else float("inf")
    out = present[(present < lo) | (present > hi)]
    if not out.empty:
        sample = ", ".join(f"{str(i)[:10]}={v:g}" for i, v in out.head(3).items())
        issues.append(
            QualityIssue(
                "units",
                "error",
                f"{name}: {len(out)} value(s) outside [{spec.lo}, {spec.hi}] "
                f"for unit {unit_of(spec.column)}: {sample}",
            )
        )
    return status, issues


def column_unit_issues(family: str, numeric_columns: Iterable[str]) -> list[QualityIssue]:
    """Every numeric column must name its unit (see `store.arctic.UNIT_SUFFIXES`)."""
    bad = sorted(c for c in numeric_columns if c not in UNITLESS_COLUMNS and unit_of(c) is None)
    if not bad:
        return []
    return [QualityIssue("units", "error", f"{family}: numeric column(s) without a unit: {bad}")]


def compare(
    name: str, a: pd.Series, b: pd.Series, tolerance_pct: float, min_overlap: int = 3
) -> list[QualityIssue]:
    """Compare two daily (or monthly) series over the dates both have. Warn on big gaps."""
    both = pd.concat({"a": a, "b": b}, axis=1).dropna()
    if len(both) < min_overlap:
        return []
    total_a, total_b = float(both["a"].sum()), float(both["b"].sum())
    scale = max(abs(total_a), abs(total_b))
    if scale == 0:
        return []
    diff_pct = abs(total_a - total_b) / scale * 100
    if diff_pct <= tolerance_pct:
        return []
    return [
        QualityIssue(
            "cross_source",
            "warning",
            f"{name}: differ by {diff_pct:.0f}% over {len(both)} shared dates "
            f"({total_a:.2f} vs {total_b:.2f}, tolerance {tolerance_pct:.0f}%)",
        )
    ]


@dataclass
class StoredData:
    """Everything the audit reads, already loaded. Series are indexed by date."""

    series: dict[str, pd.Series]  # "family:column[:country]" -> values
    numeric_columns: dict[str, list[str]]  # family -> numeric column names
    stores: frozenset[str] = frozenset()  # which stores were read: "postgres", "arctic"
    ttf_daily: pd.Series | None = None  # EUR/MWh by trade date
    imf_monthly: pd.Series | None = None  # EUR/MWh by month start
    lng_alsi: dict[str, pd.Series] | None = None  # country -> TWh/day
    lng_entsog: dict[str, pd.Series] | None = None
    storage_agsi_net: dict[str, pd.Series] | None = None  # country -> net withdrawal TWh/day
    storage_entsog_net: dict[str, pd.Series] | None = None


def spec_for(name: str) -> SeriesSpec | None:
    family, column, *_ = name.split(":")
    return SPECS.get(f"{family}:{column}")


def store_of(family: str) -> str:
    return "arctic" if "/" in family else "postgres"


def run_audit(
    data: StoredData, start: date, today: date
) -> tuple[list[SeriesStatus], list[QualityIssue]]:
    statuses: list[SeriesStatus] = []
    issues: list[QualityIssue] = []
    for key, expected in SPECS.items():
        if store_of(expected.family) not in data.stores:
            continue
        if not any(name == key or name.startswith(key + ":") for name in data.series):
            issues.append(
                QualityIssue("missing", "warning", f"{key}: nothing stored since {start}")
            )
    for family, columns in sorted(data.numeric_columns.items()):
        issues += column_unit_issues(family, columns)
    for name, series in sorted(data.series.items()):
        spec = spec_for(name)
        if spec is None:
            continue
        status, found = audit_series(name, spec, series, start, today)
        statuses.append(status)
        issues += found
    if data.ttf_daily is not None and data.imf_monthly is not None:
        ttf = data.ttf_daily.copy()
        ttf.index = pd.DatetimeIndex(ttf.index).to_period("M").to_timestamp()
        monthly = ttf.groupby(level=0).mean()
        imf = data.imf_monthly.copy()
        imf.index = pd.DatetimeIndex(imf.index).to_period("M").to_timestamp()
        issues += compare(
            "TTF=F monthly mean vs IMF EU gas", monthly, imf, TTF_VS_IMF_TOLERANCE_PCT, 1
        )
    for label, left, right, tol in (
        (
            "LNG send-out ALSI vs ENTSOG LNG entry",
            data.lng_alsi,
            data.lng_entsog,
            LNG_TOLERANCE_PCT,
        ),
        (
            "storage net withdrawal AGSI+ vs ENTSOG",
            data.storage_agsi_net,
            data.storage_entsog_net,
            STORAGE_TOLERANCE_PCT,
        ),
    ):
        if left is None or right is None:
            continue
        for country in sorted(set(left) & set(right)):
            issues += compare(f"{label} {country}", left[country], right[country], tol)
    return statuses, issues


# ---------------------------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------------------------


def _by_date(df: pd.DataFrame, date_col: str, value_col: str) -> pd.Series:
    s = pd.Series(df[value_col].to_numpy(dtype="float64"), index=pd.to_datetime(df[date_col]))
    return s.sort_index()


def load_arctic(store: TimeSeriesStore, start: date) -> StoredData:
    data = StoredData(series={}, numeric_columns={}, stores=frozenset({"arctic"}))
    library = "prices"
    lookback = start - timedelta(days=62)  # a full month before start, for monthly series
    for symbol in store.symbols(library):
        family = f"{library}/{symbol}"
        df = store.read(library, symbol, start=lookback)
        data.numeric_columns[family] = [
            str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
        ]
        df.index = pd.DatetimeIndex(df.index).tz_localize(None)  # dates only from here on
        daily = df[df.index >= pd.Timestamp(start)]
        for key, spec in SPECS.items():
            if spec.family == family and spec.column in df.columns:
                data.series[key] = (df if spec.cadence == "monthly" else daily)[spec.column]
        if symbol == "ttf_front_month":
            data.ttf_daily = daily["price_eur_per_mwh"]
        if symbol == "eu_gas_imf_monthly":
            data.imf_monthly = df["price_eur_per_mwh"]
    return data


POSTGRES_SERIES_SQL: Mapping[str, str] = {
    "storage_daily": "SELECT country_code, gas_day AS d, {col} AS v FROM storage_daily "
    "WHERE gas_day >= %s",
    "lng_daily": "SELECT country_code, gas_day AS d, {col} AS v FROM lng_daily WHERE gas_day >= %s",
    "weather_daily": "SELECT country_code, day AS d, {col} AS v FROM weather_daily "
    "WHERE day >= %s AND kind = 'observed'",
    # Flows: one series per country, the day's total over all records.
    "flows_daily": "SELECT country_code, gas_day AS d, sum({col}) AS v FROM flows_daily "
    "WHERE gas_day >= %s GROUP BY country_code, gas_day",
}

NUMERIC_COLUMNS_SQL = (
    "SELECT table_name, column_name FROM information_schema.columns "
    "WHERE table_schema = current_schema() AND table_name = ANY(%s) "
    "AND data_type IN ('double precision', 'real', 'numeric', 'integer', 'bigint', 'smallint')"
)

ENTSOG_KIND_NET_SQL = (
    "SELECT country_code, gas_day AS d, "
    "sum(CASE direction WHEN 'entry' THEN physical_flow_twh ELSE -physical_flow_twh END) AS v "
    "FROM flows_daily WHERE gas_day >= %s AND adjacent_kind = %s GROUP BY country_code, gas_day"
)


def _grouped(rows: list[tuple[object, ...]]) -> dict[str, pd.Series]:
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["country_code", "d", "v"])
    return {
        str(country): _by_date(group, "d", "v")
        for country, group in df.groupby("country_code", sort=True)
    }


def load_postgres(conn: psycopg.Connection[tuple[object, ...]], start: date) -> StoredData:
    """Read the Postgres fundamentals tables."""
    data = StoredData(series={}, numeric_columns={}, stores=frozenset({"postgres"}))
    tables = list(POSTGRES_SERIES_SQL)
    for table, column in conn.execute(NUMERIC_COLUMNS_SQL, (tables,)).fetchall():
        data.numeric_columns.setdefault(str(table), []).append(str(column))
    for key, spec in SPECS.items():
        if spec.family not in POSTGRES_SERIES_SQL:
            continue
        query = sql.SQL(POSTGRES_SERIES_SQL[spec.family]).format(col=sql.Identifier(spec.column))
        for country, s in _grouped(conn.execute(query, (start,)).fetchall()).items():
            data.series[f"{key}:{country}"] = s
    data.lng_alsi = _grouped(
        conn.execute(
            "SELECT country_code, gas_day, send_out_twh FROM lng_daily WHERE gas_day >= %s",
            (start,),
        ).fetchall()
    )
    data.lng_entsog = _grouped(conn.execute(ENTSOG_KIND_NET_SQL, (start, "lng")).fetchall())
    data.storage_agsi_net = _grouped(
        conn.execute(
            "SELECT country_code, gas_day, net_withdrawal_twh FROM storage_daily "
            "WHERE gas_day >= %s",
            (start,),
        ).fetchall()
    )
    data.storage_entsog_net = _grouped(
        conn.execute(ENTSOG_KIND_NET_SQL, (start, "storage")).fetchall()
    )
    return data


def merge(*parts: StoredData) -> StoredData:
    out = StoredData(series={}, numeric_columns={})
    for p in parts:
        out.series |= p.series
        out.numeric_columns |= p.numeric_columns
        out.stores |= p.stores
        for field in (
            "ttf_daily",
            "imf_monthly",
            "lng_alsi",
            "lng_entsog",
            "storage_agsi_net",
            "storage_entsog_net",
        ):
            if getattr(p, field) is not None:
                setattr(out, field, getattr(p, field))
    return out


def format_report(statuses: list[SeriesStatus], issues: list[QualityIssue]) -> str:
    lines = [f"{'series':<52} {'rows':>6} {'latest':>10} {'lag':>4}"]
    for s in statuses:
        latest = s.latest.isoformat() if s.latest else "-"
        lag = "-" if s.lag_days is None else str(s.lag_days)
        lines.append(f"{s.name:<52} {s.rows:>6} {latest:>10} {lag:>4}")
    lines.append("")
    if not issues:
        lines.append("No issues found.")
    for i in sorted(issues, key=lambda i: (i.severity != "error", i.check, i.message)):
        lines.append(f"{i.severity.upper():<7} [{i.check}] {i.message}")
    return "\n".join(lines)
