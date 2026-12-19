"""GIE transparency platforms: AGSI+ (gas storage) and ALSI (LNG terminals).

API docs: https://www.gie.eu/transparency-platform/GIE_API_documentation_v013.pdf

- Auth: an `x-key` header with the free API key from agsi.gie.eu (one key covers both).
- Paging: `page` from 1, `size` up to 300; the response carries `last_page`.
- Rate limit: 60 calls a minute per IP, so we pause between calls.
- Units from the API: AGSI stocks in TWh, flows in GWh/d, `full` in %; ALSI `sendOut` in
  GWh/d, `inventory.gwh` in GWh, `inventory.lng` in 1000 m3 of LNG. We convert all energy to TWh.
- Data is published daily at 19:30 CET (second run at 23:00) for the previous gas day.

Country codes are ISO 2-letter (DE, NL, FR, IT, ...), GB for the UK, and EU for the EU aggregate.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal

import httpx
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from gasdesk.ingest.common import gas_day_start_utc, get_json, parse_number, utc_now
from gasdesk.ingest.quality import (
    QualityIssue,
    check_fresh,
    check_no_gaps,
    check_range,
    check_unique,
)

log = logging.getLogger(__name__)

Dataset = Literal["agsi", "alsi"]

BASE_URLS: dict[Dataset, str] = {
    "agsi": "https://agsi.gie.eu/api",
    "alsi": "https://alsi.gie.eu/api",
}
SOURCE_NAMES: dict[Dataset, str] = {"agsi": "GIE AGSI+", "alsi": "GIE ALSI"}
PAGE_SIZE = 300
MIN_SECONDS_BETWEEN_CALLS = 1.1  # stay under 60 calls a minute

GWH_PER_TWH = 1000.0

ApiFloat = Annotated[float | None, BeforeValidator(parse_number)]


def _twh(gwh: float | None) -> float | None:
    return None if gwh is None else gwh / GWH_PER_TWH


# ---------------------------------------------------------------------------------------------
# Raw API records (as published, API units)
# ---------------------------------------------------------------------------------------------


class _Raw(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    name: str | None = None
    code: str
    gas_day_start: date = Field(alias="gasDayStart")
    updated_at: datetime | None = Field(default=None, alias="updatedAt")
    status: str | None = None


class AgsiRecord(_Raw):
    gas_in_storage_twh: ApiFloat = Field(default=None, alias="gasInStorage")
    working_gas_volume_twh: ApiFloat = Field(default=None, alias="workingGasVolume")
    full_pct: ApiFloat = Field(default=None, alias="full")
    injection_gwh_d: ApiFloat = Field(default=None, alias="injection")
    withdrawal_gwh_d: ApiFloat = Field(default=None, alias="withdrawal")
    net_withdrawal_gwh_d: ApiFloat = Field(default=None, alias="netWithdrawal")
    injection_capacity_gwh_d: ApiFloat = Field(default=None, alias="injectionCapacity")
    withdrawal_capacity_gwh_d: ApiFloat = Field(default=None, alias="withdrawalCapacity")
    consumption_twh: ApiFloat = Field(default=None, alias="consumption")


class AlsiStock(BaseModel):
    model_config = ConfigDict(extra="ignore")

    lng: ApiFloat = None  # 1000 m3 of LNG
    gwh: ApiFloat = None


class AlsiRecord(_Raw):
    inventory: AlsiStock = Field(default_factory=AlsiStock)
    dtmi: AlsiStock = Field(default_factory=AlsiStock)
    send_out_gwh_d: ApiFloat = Field(default=None, alias="sendOut")
    dtrs_gwh_d: ApiFloat = Field(default=None, alias="dtrs")
    contracted_capacity_gwh_d: ApiFloat = Field(default=None, alias="contractedCapacity")
    available_capacity_gwh_d: ApiFloat = Field(default=None, alias="availableCapacity")


# ---------------------------------------------------------------------------------------------
# Normalised rows (stored units: TWh, %; unit in every column name)
# ---------------------------------------------------------------------------------------------


class _GieRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    country_code: str
    gas_day: date
    gas_day_start_utc: datetime
    status: str | None
    published_at_utc: datetime | None
    source: str
    source_url: str
    ingested_at_utc: datetime


class StorageDay(_GieRow):
    """One gas day of storage for a country (or EU), from AGSI+."""

    gas_in_storage_twh: float | None
    working_gas_volume_twh: float | None
    full_pct: float | None
    injection_twh: float | None
    withdrawal_twh: float | None
    net_withdrawal_twh: float | None
    injection_capacity_twh_per_day: float | None
    withdrawal_capacity_twh_per_day: float | None
    consumption_twh: float | None


class LngDay(_GieRow):
    """One gas day of LNG terminal activity for a country (or EU), from ALSI."""

    send_out_twh: float | None
    inventory_twh: float | None
    inventory_lng_1000m3: float | None
    dtmi_twh: float | None
    dtrs_twh_per_day: float | None
    contracted_capacity_twh_per_day: float | None
    available_capacity_twh_per_day: float | None


# ---------------------------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------------------------


def _query(country: str, start: date, end: date) -> dict[str, str | int]:
    params: dict[str, str | int] = {"from": start.isoformat(), "to": end.isoformat()}
    if country.upper() == "EU":
        params["type"] = "eu"
    else:
        params["country"] = country.upper()
    return params


def source_url(dataset: Dataset, country: str, start: date, end: date) -> str:
    """Citable request URL (no key, no paging)."""
    return str(httpx.URL(BASE_URLS[dataset], params=_query(country, start, end)))


def fetch(
    dataset: Dataset,
    country: str,
    start: date,
    end: date,
    *,
    api_key: str,
    client: httpx.Client,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Fetch every page of daily aggregate records for one country between start and end."""
    records: list[dict[str, Any]] = []
    page, last_page = 1, 1
    while page <= last_page:
        if page > 1:
            sleep(MIN_SECONDS_BETWEEN_CALLS)
        params = {**_query(country, start, end), "page": page, "size": PAGE_SIZE}
        body = get_json(
            client, BASE_URLS[dataset], params=params, headers={"x-key": api_key}, sleep=sleep
        )
        if not isinstance(body, dict) or "data" not in body:
            raise ValueError(f"unexpected {dataset} response for {country}: {str(body)[:200]}")
        records.extend(body["data"])
        last_page = int(body.get("last_page") or 1)
        page += 1
    log.info("%s %s %s..%s: %d records", dataset, country, start, end, len(records))
    return records


# ---------------------------------------------------------------------------------------------
# Parsing and normalisation
# ---------------------------------------------------------------------------------------------


def _common(rec: _Raw, dataset: Dataset, country: str, url: str, now: datetime) -> dict[str, Any]:
    return {
        "country_code": country.upper(),
        "gas_day": rec.gas_day_start,
        "gas_day_start_utc": gas_day_start_utc(rec.gas_day_start),
        "status": rec.status,
        "published_at_utc": rec.updated_at,
        "source": SOURCE_NAMES[dataset],
        "source_url": url,
        "ingested_at_utc": now,
    }


def _in_range(raw: list[dict[str, Any]], start: date, end: date, model: type[_Raw]) -> list[Any]:
    parsed = [model.model_validate(r) for r in raw]
    return [r for r in parsed if start <= r.gas_day_start <= end]


def parse_storage(
    raw: list[dict[str, Any]], country: str, start: date, end: date, now: datetime | None = None
) -> list[StorageDay]:
    now = now or utc_now()
    url = source_url("agsi", country, start, end)
    rows = []
    rec: AgsiRecord
    for rec in _in_range(raw, start, end, AgsiRecord):
        rows.append(
            StorageDay(
                **_common(rec, "agsi", country, url, now),
                gas_in_storage_twh=rec.gas_in_storage_twh,
                working_gas_volume_twh=rec.working_gas_volume_twh,
                full_pct=rec.full_pct,
                injection_twh=_twh(rec.injection_gwh_d),
                withdrawal_twh=_twh(rec.withdrawal_gwh_d),
                net_withdrawal_twh=_twh(rec.net_withdrawal_gwh_d),
                injection_capacity_twh_per_day=_twh(rec.injection_capacity_gwh_d),
                withdrawal_capacity_twh_per_day=_twh(rec.withdrawal_capacity_gwh_d),
                consumption_twh=rec.consumption_twh,
            )
        )
    return sorted(rows, key=lambda r: r.gas_day)


def parse_lng(
    raw: list[dict[str, Any]], country: str, start: date, end: date, now: datetime | None = None
) -> list[LngDay]:
    now = now or utc_now()
    url = source_url("alsi", country, start, end)
    rows = []
    rec: AlsiRecord
    for rec in _in_range(raw, start, end, AlsiRecord):
        rows.append(
            LngDay(
                **_common(rec, "alsi", country, url, now),
                send_out_twh=_twh(rec.send_out_gwh_d),
                inventory_twh=_twh(rec.inventory.gwh),
                inventory_lng_1000m3=rec.inventory.lng,
                dtmi_twh=_twh(rec.dtmi.gwh),
                dtrs_twh_per_day=_twh(rec.dtrs_gwh_d),
                contracted_capacity_twh_per_day=_twh(rec.contracted_capacity_gwh_d),
                available_capacity_twh_per_day=_twh(rec.available_capacity_gwh_d),
            )
        )
    return sorted(rows, key=lambda r: r.gas_day)


# ---------------------------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------------------------

# Data lands at 19:30 CET for the previous gas day, so up to 3 days' lag is normal.
MAX_LAG_DAYS = 3


def _label(row: _GieRow) -> str:
    return f"{row.country_code} {row.gas_day.isoformat()}"


def _series_checks(
    rows: list[StorageDay] | list[LngDay], start: date, end: date, today: date
) -> list[QualityIssue]:
    if not rows:
        return [QualityIssue("non_empty", "warning", f"no rows for {start}..{end}")]
    issues = check_unique(rows, lambda r: (r.country_code, r.gas_day))
    by_series: dict[str, set[date]] = defaultdict(set)
    for r in rows:
        by_series[r.country_code].add(r.gas_day)
    # Recent days may legitimately be unpublished, so only look for gaps up to the lag window.
    last_expected = min(end, today - timedelta(days=MAX_LAG_DAYS))
    if start <= last_expected:
        issues += check_no_gaps(by_series, start, last_expected)
    if (today - end).days <= MAX_LAG_DAYS:
        for series, days in by_series.items():
            issues += check_fresh(max(days, default=None), today, MAX_LAG_DAYS, series)
    no_data = [r for r in rows if r.status == "N"]
    if no_data:
        issues.append(
            QualityIssue("status", "warning", f"{len(no_data)} row(s) flagged 'no data' by GIE")
        )
    return issues


def check_storage(
    rows: list[StorageDay], start: date, end: date, today: date
) -> list[QualityIssue]:
    issues = _series_checks(rows, start, end, today)
    for field in (
        "gas_in_storage_twh",
        "working_gas_volume_twh",
        "injection_twh",
        "withdrawal_twh",
    ):
        issues += check_range(rows, field, 0.0, None, _label)
    issues += check_range(rows, "full_pct", 0.0, 105.0, _label)
    over = [
        _label(r)
        for r in rows
        if r.gas_in_storage_twh is not None
        and r.working_gas_volume_twh
        and r.gas_in_storage_twh > r.working_gas_volume_twh * 1.05
    ]
    if over:
        issues.append(
            QualityIssue(
                "storage_within_capacity",
                "error",
                f"gas in storage exceeds working gas volume by >5%: {', '.join(over[:5])}",
            )
        )
    return issues


def check_lng(rows: list[LngDay], start: date, end: date, today: date) -> list[QualityIssue]:
    issues = _series_checks(rows, start, end, today)
    for field in ("send_out_twh", "inventory_twh", "dtmi_twh"):
        issues += check_range(rows, field, 0.0, None, _label)
    return issues
