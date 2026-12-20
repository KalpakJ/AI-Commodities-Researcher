import os
import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import psycopg
import pytest

from gasdesk import cli
from gasdesk.config import Settings
from gasdesk.ingest import audit, entsog, gie, prices
from gasdesk.ingest.quality import QualityIssue
from gasdesk.store import postgres
from gasdesk.store.arctic import TimeSeriesStore
from tests.conftest import load_fixture

TODAY = date(2026, 12, 18)
NOW = datetime(2026, 12, 18, 20, tzinfo=UTC)


def daily(start: date, values: list[float | None], weekdays: bool = False) -> pd.Series:
    index = (
        pd.bdate_range(start, periods=len(values))
        if weekdays
        else pd.date_range(start, periods=len(values))
    )
    return pd.Series(values, index=index, dtype="float64")


STORAGE = audit.SPECS["storage_daily:gas_in_storage_twh"]
TTF = audit.SPECS["prices/ttf_front_month:price_eur_per_mwh"]


def checks(issues: list[QualityIssue]) -> dict[str, str]:
    return {i.check: i.severity for i in issues}


def test_clean_series_has_no_issues() -> None:
    s = daily(date(2026, 12, 1), [150.0] * 16)  # 1..16 Dec, lag 2
    status, issues = audit.audit_series("storage DE", STORAGE, s, date(2026, 12, 1), TODAY)
    assert issues == []
    assert status.latest == date(2026, 12, 16)
    assert status.lag_days == 2


def test_stale_warns_then_errors() -> None:
    s = daily(date(2026, 12, 1), [150.0] * 12)  # latest 12 Dec, lag 6 = 2x normal
    _, issues = audit.audit_series("s", STORAGE, s, date(2026, 12, 1), TODAY)
    assert checks(issues)["stale"] == "warning"
    s = daily(date(2026, 12, 1), [150.0] * 10)  # latest 10 Dec, lag 8
    _, issues = audit.audit_series("s", STORAGE, s, date(2026, 12, 1), TODAY)
    assert checks(issues)["stale"] == "error"


def test_gaps_ignore_weekends_for_prices() -> None:
    s = daily(date(2026, 11, 30), [30.0] * 14, weekdays=True)  # 30 Nov..17 Dec, weekdays
    _, issues = audit.audit_series("ttf", TTF, s, date(2026, 11, 30), TODAY)
    assert issues == []
    _, issues = audit.audit_series("ttf", TTF, s.drop(s.index[3]), date(2026, 11, 30), TODAY)
    gap = next(i for i in issues if i.check == "gaps")
    assert "1 missing weekday(s)" in gap.message
    assert "2026-12-03" in gap.message


def test_unit_and_null_checks() -> None:
    values: list[float | None] = [150.0] * 14
    values += [150_000.0, None, None]  # a GWh value slipped in, then two empty days
    s = daily(date(2026, 12, 1), values)
    _, issues = audit.audit_series("s", STORAGE, s, date(2026, 12, 1), TODAY)
    assert checks(issues)["units"] == "error"
    assert checks(issues)["nulls"] == "warning"


def test_column_unit_issues() -> None:
    assert audit.column_unit_issues("t", ["flow_twh", "cities_used"]) == []
    (issue,) = audit.column_unit_issues("t", ["flow_twh", "price"])
    assert issue.severity == "error"
    assert "price" in issue.message


def test_compare_flags_large_differences_only() -> None:
    a = daily(date(2026, 12, 1), [1.0, 1.0, 1.0, 1.0])
    assert audit.compare("x", a, a * 1.1, 30.0) == []
    (issue,) = audit.compare("x", a, a * 2, 30.0)
    assert issue.check == "cross_source"
    assert audit.compare("x", a, a.iloc[:2] * 5, 30.0) == []  # too little overlap


def test_run_audit_cross_checks_ttf_against_imf() -> None:
    ttf = daily(date(2026, 11, 2), [30.0] * 20, weekdays=True)
    imf = pd.Series([45.0], index=pd.DatetimeIndex([pd.Timestamp(2026, 11, 1)]))
    data = audit.StoredData(series={}, numeric_columns={}, ttf_daily=ttf, imf_monthly=imf)
    _, issues = audit.run_audit(data, date(2026, 11, 1), TODAY)
    assert [i.check for i in issues] == ["cross_source"]
    data.imf_monthly = imf * 0 + 31.0
    assert audit.run_audit(data, date(2026, 11, 1), TODAY)[1] == []


def test_run_audit_cross_checks_lng_by_country() -> None:
    alsi = {"FR": daily(date(2026, 12, 1), [0.30] * 5), "DE": daily(date(2026, 12, 1), [0.2] * 5)}
    ent = {"FR": daily(date(2026, 12, 1), [0.10] * 5), "DE": daily(date(2026, 12, 1), [0.21] * 5)}
    data = audit.StoredData(series={}, numeric_columns={}, lng_alsi=alsi, lng_entsog=ent)
    _, issues = audit.run_audit(data, date(2026, 12, 1), TODAY)
    assert len(issues) == 1
    assert "FR" in issues[0].message


def test_load_arctic_and_report(tmp_path: Path) -> None:
    store = TimeSeriesStore(f"lmdb://{tmp_path.as_posix()}/arctic")
    obs = [prices.Observation(d.date(), 30.0) for d in pd.bdate_range("2026-11-02", "2026-12-16")]
    store.upsert(
        prices.LIBRARY, "ttf_front_month", prices.ttf_frame(obs, "https://example.test", NOW)
    )
    data = audit.load_arctic(store, date(2026, 11, 1))
    assert data.numeric_columns == {"prices/ttf_front_month": ["price_eur_per_mwh"]}
    assert data.ttf_daily is not None
    statuses, issues = audit.run_audit(data, date(2026, 11, 1), TODAY)
    # Only TTF is stored; the other price symbols are reported missing.
    assert {i.check for i in issues} == {"missing"}
    assert len(issues) == 3
    report = audit.format_report(statuses, issues)
    assert "prices/ttf_front_month:price_eur_per_mwh" in report
    assert "WARNING [missing] prices/henry_hub_spot" in report
    assert "No issues found." in audit.format_report(statuses, [])


def test_quality_cli_arctic_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    uri = f"lmdb://{tmp_path.as_posix()}/arctic"
    monkeypatch.setattr(cli, "Settings", lambda: Settings(_env_file=None, arctic_uri=uri))
    # An empty store has nothing to audit, so nothing fails.
    assert cli.main(["quality", "--no-postgres"]) == 0


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    url = os.environ.get("GASDESK_TEST_DATABASE_URL") or Settings().database_url
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with postgres.connect(url) as c:
        c.execute(f"CREATE SCHEMA {schema}".encode())
        c.execute(f"SET search_path TO {schema}".encode())
        try:
            postgres.apply_schema(c)
            yield c
        finally:
            c.rollback()
            c.execute(f"DROP SCHEMA {schema} CASCADE".encode())
            c.commit()


@pytest.mark.integration
def test_load_postgres(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    start, end = date(2026, 12, 14), date(2026, 12, 16)
    raw = load_fixture("agsi_de_page1.json")["data"] + load_fixture("agsi_de_page2.json")["data"]
    postgres.upsert(conn, gie.parse_storage(raw, "DE", start, end, now=NOW))
    flows, _ = entsog.parse(load_fixture("entsog_de.json")["aggregatedData"], "DE", start, end)
    postgres.upsert(conn, flows)
    data = audit.load_postgres(conn, start - timedelta(days=1))
    assert set(data.series) >= {
        "storage_daily:gas_in_storage_twh:DE",
        "flows_daily:physical_flow_twh:DE",
    }
    assert "physical_flow_twh" in data.numeric_columns["flows_daily"]
    assert data.storage_entsog_net is not None
    assert data.storage_entsog_net["DE"].iloc[0] == pytest.approx(1.215)
    statuses, issues = audit.run_audit(data, start, TODAY)
    assert {s.name for s in statuses} >= {"storage_daily:gas_in_storage_twh:DE"}
    assert not [i for i in issues if i.check == "units"]
    missing = {i.message.split(":")[0] for i in issues if i.check == "missing"}
    assert "lng_daily" in missing
    assert not any(m.startswith("prices/") for m in missing)
