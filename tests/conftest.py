import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
import pytest

from gasdesk.config import Settings
from gasdesk.ingest import prices
from gasdesk.store import postgres
from gasdesk.store.arctic import INDEX_NAME, TimeSeriesStore

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def no_sleep() -> list[float]:
    """Collects requested sleeps instead of sleeping. Pass `.append` as the sleep function."""
    return []


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    url = os.environ.get("GASDESK_TEST_DATABASE_URL") or Settings().database_url
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with postgres.connect(url) as c:
        c.execute(f"CREATE SCHEMA {schema}".encode())
        c.execute(f"SET search_path TO {schema}, public".encode())  # pgvector is in public
        try:
            postgres.apply_schema(c)
            yield c
        finally:
            c.rollback()
            c.execute(f"DROP SCHEMA {schema} CASCADE".encode())
            c.commit()


def price_frame(days: list[str], columns: dict[str, object]) -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(days).tz_localize("UTC"), name=INDEX_NAME)
    return pd.DataFrame(columns, index=index)


@pytest.fixture
def price_store(tmp_path: Path) -> TimeSeriesStore:
    """A temporary ArcticDB with a few days of TTF, Henry Hub and IMF prices."""
    s = TimeSeriesStore(f"lmdb://{tmp_path.as_posix()}/arctic")
    s.upsert(
        prices.LIBRARY,
        "ttf_front_month",
        price_frame(
            ["2026-12-15", "2026-12-16", "2026-12-17"],
            {
                "price_eur_per_mwh": [30.1, 31.2, 29.8],
                "source": "Yahoo Finance TTF=F",
                "source_url": "https://batch.test/ttf",
            },
        ),
    )
    s.upsert(
        prices.LIBRARY,
        "henry_hub_spot",
        price_frame(
            ["2026-12-15", "2026-12-16"],
            {
                "price_usd_per_mmbtu": [3.5, 3.6],
                "price_eur_per_mwh": [11.2, float("nan")],  # no FX rate on the 16th
                "fx_rate_usd_per_eur": [1.05, float("nan")],
                "source": "EIA RNGWHHD",
                "source_url": "https://batch.test/eia",
                "fx_source_url": "https://batch.test/fred",
            },
        ),
    )
    s.upsert(
        prices.LIBRARY,
        "eu_gas_imf_monthly",
        price_frame(
            ["2026-09-01", "2026-10-01"],
            {
                "price_usd_per_mmbtu": [11.0, 12.0],
                "price_eur_per_mwh": [35.0, 38.0],
                "source": "FRED PNGASEUUSDM",
                "source_url": "https://batch.test/imf",
            },
        ),
    )
    return s
