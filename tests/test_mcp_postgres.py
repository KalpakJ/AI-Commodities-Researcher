"""Postgres-backed data tools, directly and through the MCP server.

Run with `uv run pytest -m integration` after `docker compose up -d`. Each test loads the
ingestion fixtures into a throwaway schema.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from urllib.parse import parse_qs, urlparse

import anyio
import psycopg
import pytest

from gasdesk.ingest import entsog, gie, openmeteo
from gasdesk.mcp_server import server, tools
from gasdesk.store import postgres
from gasdesk.store.arctic import TimeSeriesStore
from tests.conftest import load_fixture

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 18, 20, tzinfo=UTC)
START, END = date(2026, 12, 14), date(2026, 12, 16)
TODAY = date(2026, 12, 18)

Conn = psycopg.Connection[tuple[object, ...]]


@pytest.fixture
def loaded(conn: Conn) -> Conn:
    raw = load_fixture("agsi_de_page1.json")["data"] + load_fixture("agsi_de_page2.json")["data"]
    postgres.upsert(conn, gie.parse_storage(raw, "DE", START, END, now=NOW))
    postgres.upsert(
        conn, gie.parse_lng(load_fixture("alsi_eu.json")["data"], "EU", START, END, now=NOW)
    )
    weather = openmeteo.parse(
        load_fixture("openmeteo_archive_nl.json"), "NL", "observed", "https://x.test", now=NOW
    )
    postgres.upsert(conn, weather)
    flows, _ = entsog.parse(load_fixture("entsog_de.json")["aggregatedData"], "DE", START, END)
    postgres.upsert(conn, flows)
    return conn


def test_storage(loaded: Conn) -> None:
    result = tools.get_storage(loaded, "de", START, END, today=TODAY)
    assert [p.gas_day for p in result.data] == [START, date(2026, 12, 15), END]
    assert result.data[-1].gas_in_storage_twh == pytest.approx(176.4321)
    [citation] = result.source
    assert citation.dataset == "GIE AGSI+"
    assert (citation.first_date, citation.last_date) == (START, END)
    assert citation.url == "https://agsi.gie.eu/api?from=2026-12-14&to=2026-12-16&country=DE"


def test_storage_outside_range_names_stored_range(loaded: Conn) -> None:
    with pytest.raises(tools.NoData, match="stored: 2026-12-14 to 2026-12-16"):
        tools.get_storage(loaded, "DE", date(2026, 1, 1), date(2026, 1, 31), today=TODAY)
    with pytest.raises(tools.NoData, match="nothing is stored"):
        tools.get_storage(loaded, "FR", None, None, today=TODAY)


def test_lng(loaded: Conn) -> None:
    result = tools.get_lng(loaded, "EU", START, END, today=TODAY)
    assert result.data[-1].send_out_twh == pytest.approx(2.1558)
    assert result.source[0].dataset == "GIE ALSI"
    assert result.source[0].url.startswith("https://alsi.gie.eu/api?")


def test_weather(loaded: Conn) -> None:
    result = tools.get_weather(
        loaded, "NL", date(2026, 12, 1), date(2026, 12, 31), "observed", today=TODAY
    )
    by_day = {p.day: p.hdd_degree_days for p in result.data}
    assert by_day[date(2026, 12, 10)] == pytest.approx(14.861)
    [citation] = result.source
    params = parse_qs(urlparse(citation.url).query)
    assert params["start_date"] == [citation.first_date.isoformat()]
    assert params["end_date"] == [citation.last_date.isoformat()]
    with pytest.raises(tools.NoData, match="forecast weather for NL"):
        tools.get_weather(loaded, "NL", None, None, "forecast", today=TODAY)
    with pytest.raises(ValueError, match="no weather cities configured for ES"):
        tools.get_weather(loaded, "ES", None, None, "observed", today=TODAY)


def test_flows_net_by_adjacent_kind(loaded: Conn) -> None:
    result = tools.get_flows(loaded, "DE", START, START, "transmission", today=TODAY)
    [point] = result.data
    assert point.adjacent_kind == "transmission"
    assert point.net_entry_twh == pytest.approx(0.948 - 0.402)
    assert result.source[0].dataset == "ENTSOG"
    everything = tools.get_flows(loaded, "DE", START, END, None, today=TODAY)
    assert len({p.adjacent_kind for p in everything.data}) > 1


def test_storage_vs_five_year(conn: Conn) -> None:
    raw = load_fixture("agsi_de_page1.json")["data"] + load_fixture("agsi_de_page2.json")["data"]
    template = gie.parse_storage(raw, "DE", START, END, now=NOW)[0]
    fills = {2021: 60.0, 2022: 70.0, 2023: 80.0, 2024: 90.0, 2025: 75.0, 2026: 72.0}
    rows = [
        template.model_copy(
            update={"country_code": "XX", "gas_day": date(year, 12, 16), "full_pct": pct}
        )
        for year, pct in fills.items()
    ]
    postgres.upsert(conn, rows)
    result = tools.get_storage_vs_five_year(conn, "XX", None)
    [point] = result.data
    assert point.gas_day == date(2026, 12, 16)
    assert point.full_pct == 72.0
    assert point.previous_year_full_pct == 75.0
    assert (point.range_min_full_pct, point.range_max_full_pct) == (60.0, 90.0)
    assert point.range_mean_full_pct == pytest.approx(75.0)
    assert point.vs_range_mean_pp == pytest.approx(-3.0)
    [citation] = result.source
    assert (citation.first_date, citation.last_date) == (date(2021, 12, 16), date(2026, 12, 16))
    with pytest.raises(tools.NoData, match="no storage fill for XX on 2026-12-01"):
        tools.get_storage_vs_five_year(conn, "XX", date(2026, 12, 1))


def test_server_reads_postgres(loaded: Conn, price_store: TimeSeriesStore) -> None:
    @contextmanager
    def use_fixture() -> Iterator[Conn]:
        yield loaded

    backends = server.Backends(connect=use_fixture, store=lambda: price_store, today=lambda: TODAY)
    ok, text = anyio.run(
        server.call_tool, backends, "get_storage", {"country": "DE", "start": "2026-12-01"}
    )
    assert ok, text
    body = json.loads(text)
    assert body["data"][-1]["gas_day"] == "2026-12-16"
    assert body["source"][0]["dataset"] == "GIE AGSI+"
