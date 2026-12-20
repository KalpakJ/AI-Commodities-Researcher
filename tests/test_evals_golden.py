import re
from collections import Counter

import pandas as pd

from gasdesk.evals import golden
from gasdesk.store.postgres import schema_sql
from tests.test_ingest_prices import run as run_prices


def table_columns() -> dict[str, set[str]]:
    tables: dict[str, set[str]] = {}
    for name, body in re.findall(
        r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", schema_sql(), re.S
    ):
        tables[name] = {line.split()[0] for line in body.splitlines() if line.strip()} - {"PRIMARY"}
    return tables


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
        if q.expected is None:
            continue
        if q.expected.store == "arctic":
            df = frames[q.expected.table]
            assert q.expected.column in df.columns, q.id
            assert df["source"].iloc[0].startswith(q.expected_source), q.id
            assert {k.removesuffix("_from").removesuffix("_to") for k in q.expected.where} == {
                "date_utc"
            }, q.id
            continue
        cols = tables[q.expected.table]
        assert q.expected.column in cols, q.id
        for key in q.expected.where:
            assert key.removesuffix("_from").removesuffix("_to") in cols, (q.id, key)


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
