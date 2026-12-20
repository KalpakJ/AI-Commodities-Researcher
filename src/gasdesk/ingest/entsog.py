"""ENTSOG Transparency Platform: daily physical gas flows, aggregated by country. No API key.

API manual: https://transparency.entsog.eu/api/archiveDirectories/8/api-manual/ENTSOG_TP_API_UserManual_v3.0.pdf

We call `aggregatedData` with `countryKey`, `indicator=Physical Flow` and `periodType=day`. Each
record is one day of flow for one (balancing zone, operator, direction, adjacent system): for
example "entry into Germany (THE) from Transmission NO" or "exit from Germany into Storage".
`directionKey` is `entry` or `exit`; `value` is non-negative, in the record's `unit` (kWh/d).

`adjacentSystemsKey` says what is on the other side. We map it to `adjacent_kind`:
`transmission` (another TSO, usually cross-border), `lng`, `storage`, `production`,
`distribution`, `final_consumers` or `other`. Net pipeline imports for a country are entry minus
exit where `adjacent_kind = 'transmission'`.

The API caps a query at 60 seconds, so long backfills are split into monthly requests. Each
request asks one day past its chunk, so `fetch` keeps only the gas days the chunk owns; otherwise
every chunk boundary day would arrive twice.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from gasdesk.ingest.common import GAS_DAY_TZ, gas_day_start_utc, get_json, parse_number, utc_now
from gasdesk.ingest.quality import (
    QualityIssue,
    check_fresh,
    check_no_gaps,
    check_range,
    check_unique,
)

log = logging.getLogger(__name__)

URL = "https://transparency.entsog.eu/api/v1/aggregatedData"
SOURCE_NAME = "ENTSOG"
INDICATOR = "Physical Flow"
MIN_SECONDS_BETWEEN_CALLS = 1.0
CHUNK_DAYS = 31

# kWh per TWh, by source unit.
TO_TWH: dict[str, float] = {"kwh/d": 1e9, "mwh/d": 1e6, "gwh/d": 1e3}

AdjacentKind = Literal[
    "transmission", "lng", "storage", "production", "distribution", "final_consumers", "other"
]

_ADJACENT_PREFIXES: tuple[tuple[str, AdjacentKind], ...] = (
    ("transmission", "transmission"),
    ("lng", "lng"),
    ("storage", "storage"),
    ("ugs", "storage"),
    ("production", "production"),
    ("distribution", "distribution"),
    ("final", "final_consumers"),
)


def adjacent_kind(key: str | None) -> AdjacentKind:
    text = (key or "").strip().lower().replace(" ", "")
    for prefix, kind in _ADJACENT_PREFIXES:
        if text.startswith(prefix):
            return kind
    return "other"


class AggregatedRecord(BaseModel):
    """One `aggregatedData` record as published (fields we use)."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    indicator: str | None = None
    period_type: str | None = Field(default=None, alias="periodType")
    period_from: datetime = Field(alias="periodFrom")
    country_key: str = Field(alias="countryKey")
    bz_key: str | None = Field(default=None, alias="bzKey")
    operator_key: str | None = Field(default=None, alias="operatorKey")
    operator_label: str | None = Field(default=None, alias="operatorLabel")
    direction_key: str = Field(alias="directionKey")
    adjacent_systems_key: str | None = Field(default=None, alias="adjacentSystemsKey")
    adjacent_systems_label: str | None = Field(default=None, alias="adjacentSystemsLabel")
    unit: str | None = None
    value: Any = None
    flow_status: str | None = Field(default=None, alias="flowStatus")
    last_update: datetime | None = Field(default=None, alias="lastUpdateDateTime")


class FlowDay(BaseModel):
    """One gas day of physical flow for a country, operator, direction and adjacent system."""

    model_config = ConfigDict(frozen=True)

    country_code: str
    gas_day: date
    gas_day_start_utc: datetime
    balancing_zone: str
    operator_key: str
    operator_label: str | None
    direction: str  # entry | exit
    adjacent_system_key: str
    adjacent_system_label: str | None
    adjacent_kind: str
    physical_flow_twh: float | None
    flow_status: str | None  # ENTSOG: Confirmed, Provisional, ...
    published_at_utc: datetime | None
    source: str
    source_url: str
    ingested_at_utc: datetime


def gas_day_of(period_from: datetime) -> date:
    """The gas day a period starting at `period_from` belongs to (06:00 Brussels to 06:00)."""
    local = (
        period_from.astimezone(GAS_DAY_TZ)
        if period_from.tzinfo
        else period_from.replace(tzinfo=GAS_DAY_TZ)
    )
    return (local - timedelta(hours=6)).date()


def _query(country: str, start: date, end: date) -> dict[str, str | int]:
    # Ask one extra day so the last gas day is covered whichever way `to` is read; `parse`
    # drops anything outside [start, end].
    return {
        "countryKey": country.upper(),
        "indicator": INDICATOR,
        "periodType": "day",
        "from": start.isoformat(),
        "to": (end + timedelta(days=1)).isoformat(),
        "timeZone": "CET",
        "limit": -1,
    }


def source_url(country: str, start: date, end: date) -> str:
    return str(httpx.URL(URL, params=_query(country, start, end)))


def chunks(start: date, end: date, days: int = CHUNK_DAYS) -> list[tuple[date, date]]:
    out = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=days - 1), end)
        out.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return out


def _records(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        raise ValueError(f"unexpected ENTSOG response: {str(body)[:200]}")
    if "aggregatedData" in body:
        return list(body["aggregatedData"] or [])
    # ENTSOG answers "no data" with a message body instead of an empty list.
    if "message" in body and len(body) <= 2:
        return []
    lists = [v for k, v in body.items() if k != "meta" and isinstance(v, list)]
    if len(lists) != 1:
        raise ValueError(f"unexpected ENTSOG response keys: {sorted(body)}")
    return list(lists[0])


def _gas_day_of_raw(item: dict[str, Any]) -> date:
    return gas_day_of(AggregatedRecord.model_validate(item).period_from)


def fetch(
    country: str,
    start: date,
    end: date,
    *,
    client: httpx.Client,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Raw records for one country, one request per month-sized chunk."""
    records: list[dict[str, Any]] = []
    for i, (c_start, c_end) in enumerate(chunks(start, end)):
        if i:
            sleep(MIN_SECONDS_BETWEEN_CALLS)
        try:
            body = get_json(client, URL, params=_query(country, c_start, c_end), sleep=sleep)
        except httpx.HTTPStatusError as exc:
            # ENTSOG returns 404 when a window has no data.
            if exc.response.status_code == 404:
                log.warning("entsog %s %s..%s: no data (404)", country, c_start, c_end)
                continue
            raise
        # Each request reaches one day past its chunk (see `_query`); that day belongs to the
        # next chunk, so keep only this chunk's gas days or boundary days arrive twice.
        records.extend(r for r in _records(body) if c_start <= _gas_day_of_raw(r) <= c_end)
    log.info("entsog %s %s..%s: %d records", country, start, end, len(records))
    return records


def parse(
    raw: list[dict[str, Any]],
    country: str,
    start: date,
    end: date,
    now: datetime | None = None,
) -> tuple[list[FlowDay], set[str]]:
    """Normalised rows in TWh, plus the set of source units seen (for the unit check).

    Rows in an unknown unit keep `physical_flow_twh = None`; the unit check rejects the batch.
    """
    now = now or utc_now()
    url = source_url(country, start, end)
    units: set[str] = set()
    rows = []
    for item in raw:
        rec = AggregatedRecord.model_validate(item)
        if rec.indicator and rec.indicator != INDICATOR:
            continue
        gas_day = gas_day_of(rec.period_from)
        if not start <= gas_day <= end:
            continue
        unit = (rec.unit or "").strip()
        units.add(unit)
        value = parse_number(rec.value)
        factor = TO_TWH.get(unit.lower())
        rows.append(
            FlowDay(
                country_code=rec.country_key.upper(),
                gas_day=gas_day,
                gas_day_start_utc=gas_day_start_utc(gas_day),
                balancing_zone=rec.bz_key or "",
                operator_key=rec.operator_key or "",
                operator_label=rec.operator_label,
                direction=rec.direction_key.lower(),
                adjacent_system_key=rec.adjacent_systems_key or "",
                adjacent_system_label=rec.adjacent_systems_label,
                adjacent_kind=adjacent_kind(rec.adjacent_systems_key),
                physical_flow_twh=None if value is None or factor is None else value / factor,
                flow_status=rec.flow_status,
                published_at_utc=rec.last_update,
                source=SOURCE_NAME,
                source_url=url,
                ingested_at_utc=now,
            )
        )
    rows.sort(key=lambda r: (r.gas_day, r.direction, r.adjacent_system_key, r.operator_key))
    return rows, units


# ---------------------------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------------------------

MAX_LAG_DAYS = 3
# One record above this is almost certainly a unit error: all of Germany uses ~4 TWh on a cold day.
MAX_ROW_TWH = 6.0
# ENTSOG has a few isolated bad records (e.g. DE entry from Storage = 24.9 TWh on 2022-07-29).
# Up to this share of a batch is quarantined (value set to None, rest of the batch stored); more
# than that points to a systematic unit problem and the range check blocks the write.
MAX_QUARANTINE_SHARE = 0.01


def key(r: FlowDay) -> tuple[str, date, str, str, str, str]:
    return (
        r.country_code,
        r.gas_day,
        r.balancing_zone,
        r.operator_key,
        r.direction,
        r.adjacent_system_key,
    )


def _label(r: FlowDay) -> str:
    return f"{r.country_code} {r.gas_day} {r.direction} {r.adjacent_system_key}"


def quarantine_outliers(
    rows: list[FlowDay], max_share: float = MAX_QUARANTINE_SHARE
) -> tuple[list[FlowDay], list[QualityIssue]]:
    """Blank out isolated flows outside [0, MAX_ROW_TWH] so one bad record cannot block a batch.

    The row stays (the day and its metadata are real) but `physical_flow_twh` becomes None, so no
    implausible number can reach an answer. If more than `max_share` of the batch is out of
    range, rows are returned unchanged and `check` rejects the batch.
    """
    bad = [
        i
        for i, r in enumerate(rows)
        if r.physical_flow_twh is not None and not 0.0 <= r.physical_flow_twh <= MAX_ROW_TWH
    ]
    if not bad or len(bad) > max_share * len(rows):
        return rows, []
    out = list(rows)
    for i in bad:
        out[i] = rows[i].model_copy(update={"physical_flow_twh": None})
    shown = ", ".join(f"{_label(rows[i])}={rows[i].physical_flow_twh}" for i in bad[:5])
    issue = QualityIssue(
        "quarantine:physical_flow_twh",
        "warning",
        f"{len(bad)} value(s) outside [0.0, {MAX_ROW_TWH}] set to empty: {shown}",
    )
    return out, [issue]


def check(
    rows: list[FlowDay], units: set[str], start: date, end: date, today: date
) -> list[QualityIssue]:
    if not rows:
        return [QualityIssue("non_empty", "warning", f"no flow rows for {start}..{end}")]
    issues = []
    unknown = sorted(u for u in units if u.lower() not in TO_TWH)
    if unknown:
        issues.append(
            QualityIssue("unit", "error", f"unknown ENTSOG unit(s) {unknown}, expected kWh/d")
        )
    issues += check_unique(rows, key)
    issues += check_range(rows, "physical_flow_twh", 0.0, MAX_ROW_TWH, _label)
    bad_direction = sorted({r.direction for r in rows} - {"entry", "exit"})
    if bad_direction:
        issues.append(QualityIssue("direction", "error", f"unknown direction(s) {bad_direction}"))
    by_series: dict[str, set[date]] = defaultdict(set)
    for r in rows:
        by_series[r.country_code].add(r.gas_day)
    last_expected = min(end, today - timedelta(days=MAX_LAG_DAYS))
    if start <= last_expected:
        issues += check_no_gaps(by_series, start, last_expected)
    if (today - end).days <= MAX_LAG_DAYS:
        for series, days in by_series.items():
            issues += check_fresh(max(days, default=None), today, MAX_LAG_DAYS, series)
    return issues
