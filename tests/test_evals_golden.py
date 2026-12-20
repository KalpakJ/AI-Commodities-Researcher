import re
from collections import Counter
from datetime import date

import anyio
import pandas as pd
import pytest
from mcp import Client
from mcp.types import Tool
from pydantic import ValidationError

from gasdesk.evals import golden
from gasdesk.ingest import openmeteo, reports
from gasdesk.mcp_server import server
from gasdesk.store.postgres import schema_sql
from tests.test_ingest_prices import run as run_prices


def table_columns() -> dict[str, set[str]]:
    tables: dict[str, set[str]] = {}
    for name, body in re.findall(
        r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", schema_sql(), re.S
    ):
        tables[name] = {line.split()[0] for line in body.splitlines() if line.strip()} - {"PRIMARY"}
    return tables


async def toolbox_tools(backends: server.Backends) -> list[Tool]:
    async with Client(server.build_server(backends)) as client:
        return list((await client.list_tools()).tools)


def test_ids_are_unique() -> None:
    ids = [q.id for q in golden.load()]
    assert len(ids) == len(set(ids))


def arctic_frames() -> dict[str, pd.DataFrame]:
    """Every ArcticDB symbol, built from the test fixtures, keyed by `library/symbol`."""
    sink = run_prices(["fx", "ttf", "henry_hub", "imf"])
    return {f"prices/{symbol}": df for symbol, df in sink.frames.items()}


def test_lookups_reference_real_columns() -> None:
    tables = table_columns()
    frames = arctic_frames()
    for q in golden.load():
        for lookup in (q.expected, q.baseline):
            if lookup is None:
                continue
            if lookup.store == "arctic":
                df = frames[lookup.table]
                assert lookup.column in df.columns, q.id
                assert df["source"].iloc[0].startswith(q.expected_source), q.id
                assert {k.removesuffix("_from").removesuffix("_to") for k in lookup.where} == {
                    "date_utc"
                }, q.id
                continue
            cols = tables[lookup.table]
            assert lookup.column in cols, q.id
            for key in lookup.where:
                assert key.removesuffix("_from").removesuffix("_to") in cols, (q.id, key)


def test_comparisons_use_the_same_field_and_shape() -> None:
    compared = [q for q in golden.load() if q.baseline is not None]
    assert len(compared) >= 3
    for q in compared:
        assert q.expected is not None
        assert q.baseline is not None
        assert (q.expected.table, q.expected.column, q.expected.aggregate) == (
            q.baseline.table,
            q.baseline.column,
            q.baseline.aggregate,
        ), q.id
        assert q.expected.where != q.baseline.where, q.id


def test_required_calls_name_real_tools_and_arguments() -> None:
    backends = server.Backends(connect=None, store=None, today=date.today)  # type: ignore[arg-type]
    mcp_tools = {t.name: t for t in anyio.run(toolbox_tools, backends)}
    for q in golden.load():
        for call in q.required_calls:
            assert call.tool in mcp_tools, (q.id, call.tool)
            params = mcp_tools[call.tool].input_schema["properties"]
            assert set(call.arguments) <= set(params), (q.id, call.tool)


def test_europe_wide_price_question_needs_every_weather_country() -> None:
    (q,) = [q for q in golden.load() if q.id == "price-ttf-week-on-week"]
    weather = {c.arguments["country"] for c in q.required_calls if c.tool == "get_weather"}
    assert weather == set(openmeteo.COUNTRY_CITIES)


def test_baseline_and_compare_go_together() -> None:
    lookup = golden.Lookup(table="lng_daily", column="send_out_twh", where={})
    with pytest.raises(ValidationError, match="together"):
        golden.GoldenQuestion(
            id="x", question="?", expected=lookup, expected_source="GIE ALSI", baseline=lookup
        )


def test_at_least_three_questions_per_source() -> None:
    counts = Counter(q.expected_source for q in golden.load())
    assert all(
        counts[s] >= 3
        for s in (
            "GIE AGSI+",
            "GIE ALSI",
            "Open-Meteo",
            "Yahoo Finance TTF=F",
            "EIA RNGWHHD",
        )
    ), counts


def test_report_questions_cite_catalogued_documents() -> None:
    catalogue = {str(s.url): s.publisher for s in reports.load_catalogue()}
    report_questions = [q for q in golden.load() if q.expected_document is not None]
    assert len(report_questions) >= 3
    for q in report_questions:
        assert q.expected_document in catalogue, q.id
        assert catalogue[q.expected_document] == q.expected_source, q.id
        assert any(c.tool == "search_reports" for c in q.required_calls), q.id
    assert any(
        q.expects_refusal and q.required_calls[0].tool == "search_reports"
        for q in golden.load()
        if q.required_calls
    )


def test_a_report_question_has_no_stored_number() -> None:
    lookup = golden.Lookup(table="lng_daily", column="send_out_twh", where={})
    with pytest.raises(ValidationError, match="cites a document"):
        golden.GoldenQuestion(
            id="x",
            question="?",
            expected=lookup,
            expected_source="ACER",
            expected_document="https://acer.test",
        )


def test_why_question_searches_the_news() -> None:
    (q,) = [q for q in golden.load() if q.id == "price-ttf-week-on-week"]
    assert any(c.tool == "search_reports" for c in q.required_calls)
