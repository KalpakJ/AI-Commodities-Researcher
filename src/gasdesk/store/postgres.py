"""Postgres store for daily fundamentals: schema setup and idempotent upserts."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from typing import Final

import psycopg
from psycopg import sql
from pydantic import BaseModel

from gasdesk.ingest.entsog import FlowDay
from gasdesk.ingest.gie import LngDay, StorageDay
from gasdesk.ingest.openmeteo import WeatherDay

# Table name and primary key for each row model.
TABLES: Final[dict[type[BaseModel], tuple[str, tuple[str, ...]]]] = {
    StorageDay: ("storage_daily", ("country_code", "gas_day")),
    LngDay: ("lng_daily", ("country_code", "gas_day")),
    WeatherDay: ("weather_daily", ("country_code", "day", "kind")),
    FlowDay: (
        "flows_daily",
        (
            "country_code",
            "gas_day",
            "balancing_zone",
            "operator_key",
            "direction",
            "adjacent_system_key",
        ),
    ),
}


def schema_sql() -> str:
    return resources.files("gasdesk.store").joinpath("schema.sql").read_text(encoding="utf-8")


def connect(database_url: str) -> psycopg.Connection[tuple[object, ...]]:
    conn = psycopg.connect(database_url)
    conn.execute("SET TIME ZONE 'UTC'")
    return conn


def apply_schema(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    conn.execute(schema_sql().encode())
    conn.commit()


def upsert(conn: psycopg.Connection[tuple[object, ...]], rows: Sequence[BaseModel]) -> int:
    """Insert rows, replacing any existing row with the same key. Returns the row count."""
    if not rows:
        return 0
    model = type(rows[0])
    table, key = TABLES[model]
    columns = list(model.model_fields)
    updates = [c for c in columns if c not in key]
    query = sql.SQL(
        "INSERT INTO {table} ({cols}) VALUES ({vals}) ON CONFLICT ({key}) DO UPDATE SET {sets}"
    ).format(
        table=sql.Identifier(table),
        cols=sql.SQL(", ").join(map(sql.Identifier, columns)),
        vals=sql.SQL(", ").join(sql.Placeholder() * len(columns)),
        key=sql.SQL(", ").join(map(sql.Identifier, key)),
        sets=sql.SQL(", ").join(
            sql.SQL("{c} = EXCLUDED.{c}").format(c=sql.Identifier(c)) for c in updates
        ),
    )
    with conn.cursor() as cur:
        cur.executemany(query, [tuple(getattr(r, c) for c in columns) for r in rows])
    conn.commit()
    return len(rows)
