"""The MCP server as a client sees it: tool list, schemas, results and errors.

Calls go through a real in-process MCP client. Postgres is replaced by a connection that fails,
so these tests need no services; the Postgres-backed tools are tested in test_mcp_postgres.py.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import anyio
import psycopg
import pytest
from mcp import Client

from gasdesk import cli
from gasdesk.mcp_server import server, tools
from gasdesk.store.arctic import TimeSeriesStore

EXPECTED_TOOLS = {
    "get_storage",
    "get_storage_vs_five_year",
    "get_lng",
    "get_weather",
    "get_flows",
    "get_prices",
    "search_reports",
}


@contextmanager
def postgres_down() -> Iterator[tools.Conn]:
    raise psycopg.OperationalError("connection refused")
    yield  # pragma: no cover


@pytest.fixture
def backends(price_store: TimeSeriesStore) -> server.Backends:
    return server.Backends(
        connect=postgres_down, store=lambda: price_store, today=lambda: date(2026, 12, 18)
    )


def call(backends: server.Backends, name: str, args: dict[str, Any]) -> tuple[bool, str]:
    return anyio.run(server.call_tool, backends, name, args)


def test_lists_every_tool_with_a_description(backends: server.Backends) -> None:
    listed = anyio.run(server.list_tools, backends)
    assert {name for name, _ in listed} == EXPECTED_TOOLS
    assert all(description for _, description in listed)


def test_every_tool_declares_data_and_source() -> None:
    async def schemas() -> dict[str, dict[str, Any]]:
        async with Client(server.build_server(backends_for_schema())) as client:
            listed = await client.list_tools()
        return {t.name: t.output_schema or {} for t in listed.tools}

    for name, schema in anyio.run(schemas).items():
        assert set(schema["required"]) == {"data", "source"}, name
        assert schema["properties"]["source"]["items"]["$ref"].endswith("/Citation"), name


def backends_for_schema() -> server.Backends:
    return server.Backends(
        connect=postgres_down,
        store=lambda: pytest.fail("not called"),
        today=lambda: date(2026, 12, 18),
    )


def test_call_prices_returns_data_and_source(backends: server.Backends) -> None:
    ok, text = call(backends, "get_prices", {"series": "ttf", "start": "2026-12-16"})
    assert ok, text
    body = json.loads(text)
    assert [row["price_eur_per_mwh"] for row in body["data"]] == [31.2, 29.8]
    assert body["source"][0]["dataset"] == "Yahoo Finance TTF=F"
    assert body["source"][0]["first_date"] == "2026-12-16"


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("get_storage", {"country": "EU"}, "Postgres store is unavailable"),
        ("get_prices", {"series": "ttf", "start": "2025-01-01"}, "shorter range"),
        ("get_prices", {"series": "ttf", "end": "2026-01-31"}, "stored: 2026-12-15"),
        ("get_prices", {"series": "brent"}, "get_prices"),
        ("get_lng", {"country": "Germany"}, "2-letter"),
    ],
)
def test_errors_reach_the_agent_as_text(
    backends: server.Backends, name: str, args: dict[str, Any], message: str
) -> None:
    ok, text = call(backends, name, args)
    assert not ok
    assert message in text


def test_cli_call_and_tools(
    price_store: TimeSeriesStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GASDESK_ARCTIC_URI", price_store.uri)
    assert cli.main(["mcp", "tools"]) == 0
    assert "get_storage_vs_five_year" in capsys.readouterr().out

    assert cli.main(["mcp", "call", "get_prices", "--args", '{"series": "ttf"}']) == 0
    assert json.loads(capsys.readouterr().out)["data"][-1]["price_eur_per_mwh"] == 29.8

    monkeypatch.setenv("GASDESK_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    assert cli.main(["mcp", "call", "get_storage", "--args", '{"country": "EU"}']) == 1
    assert "Postgres store is unavailable" in capsys.readouterr().err

    assert cli.main(["mcp", "call"]) == 2


def test_search_reports_without_an_embedder_says_so(backends: server.Backends) -> None:
    ok, text = call(backends, "search_reports", {"query": "LNG"})
    assert not ok
    assert "not configured" in text


def test_search_reports_with_postgres_down_says_so(backends: server.Backends) -> None:
    from gasdesk.store.embeddings import HashEmbedder

    with_embedder = server.Backends(
        connect=backends.connect,
        store=backends.store,
        today=backends.today,
        embedder=HashEmbedder,
    )
    ok, text = call(with_embedder, "search_reports", {"query": "LNG", "limit": 3})
    assert not ok
    assert "Postgres store is unavailable" in text
