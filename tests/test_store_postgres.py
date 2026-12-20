"""Postgres store tests. Run with `uv run pytest -m integration` after `docker compose up -d`.

Each test works in a throwaway schema, so it never touches real tables.
"""

import os
import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime

import psycopg
import pytest

from gasdesk.config import Settings
from gasdesk.ingest import entsog, gie, openmeteo
from gasdesk.store import postgres
from tests.conftest import load_fixture

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 18, 20, tzinfo=UTC)
START, END = date(2026, 12, 14), date(2026, 12, 16)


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


def storage_rows() -> list[gie.StorageDay]:
    raw = load_fixture("agsi_de_page1.json")["data"] + load_fixture("agsi_de_page2.json")["data"]
    return gie.parse_storage(raw, "DE", START, END, now=NOW)


def test_apply_schema_is_idempotent(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    postgres.apply_schema(conn)


def test_upsert_storage_round_trip(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    assert postgres.upsert(conn, storage_rows()) == 3
    row = conn.execute(
        "SELECT gas_in_storage_twh, withdrawal_twh, gas_day_start_utc, source "
        "FROM storage_daily WHERE country_code = 'DE' AND gas_day = '2026-12-16'"
    ).fetchone()
    assert row == (
        pytest.approx(176.4321),
        pytest.approx(1.3852),
        datetime(2026, 12, 16, 5, tzinfo=UTC),
        "GIE AGSI+",
    )


def test_upsert_replaces_revised_rows(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    rows = storage_rows()
    postgres.upsert(conn, rows)
    revised = [r.model_copy(update={"gas_in_storage_twh": 180.0, "status": "C"}) for r in rows]
    postgres.upsert(conn, revised)
    count, total = conn.execute(
        "SELECT count(*), sum(gas_in_storage_twh) FROM storage_daily"
    ).fetchone() or (0, 0)
    assert count == 3
    assert total == pytest.approx(540.0)


def test_upsert_lng_and_weather(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    lng = gie.parse_lng(load_fixture("alsi_eu.json")["data"], "EU", START, END, now=NOW)
    weather = openmeteo.parse(
        load_fixture("openmeteo_archive_nl.json"), "NL", "observed", "https://x.test", now=NOW
    )
    assert postgres.upsert(conn, lng) == 2
    assert postgres.upsert(conn, weather) == 2
    send_out = conn.execute(
        "SELECT send_out_twh FROM lng_daily WHERE gas_day = '2026-12-16'"
    ).fetchone()
    assert send_out == (pytest.approx(2.1558),)
    hdd = conn.execute(
        "SELECT hdd_degree_days FROM weather_daily WHERE day = '2026-12-10' AND kind = 'observed'"
    ).fetchone()
    assert hdd == (pytest.approx(14.861),)


def test_upsert_nothing(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    assert postgres.upsert(conn, []) == 0


def test_upsert_flows(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    rows, _ = entsog.parse(load_fixture("entsog_de.json")["aggregatedData"], "DE", START, END)
    assert postgres.upsert(conn, rows) == 15
    assert postgres.upsert(conn, rows) == 15  # idempotent
    net = conn.execute(
        "SELECT sum(CASE direction WHEN 'entry' THEN physical_flow_twh ELSE -physical_flow_twh END)"
        " FROM flows_daily WHERE gas_day = '2026-12-14' AND adjacent_kind = 'transmission'"
    ).fetchone()
    assert net == (pytest.approx(0.948 - 0.402),)
    assert conn.execute("SELECT count(*) FROM flows_daily").fetchone() == (15,)
