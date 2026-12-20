"""ArcticDB time-series store: prices now, the analysis layer later.

ArcticDB keeps versioned pandas DataFrames ("symbols") grouped into libraries. GasDesk uses the
local LMDB backend, so it runs from a folder on disk with no server (default `data/arcticdb`).

Conventions, enforced on every write:
- The index is a sorted, unique, timezone-aware UTC `DatetimeIndex` named `date_utc`. A daily
  series is stamped at 00:00 UTC of its trade date (or gas day).
- Every numeric column names its unit (`price_eur_per_mwh`, `flow_twh`, ...), see `UNIT_SUFFIXES`.
- Every row carries `source` and `source_url` so the agent can cite it.

Libraries: `prices` (TTF, Henry Hub, FX). Symbols are lower-case snake_case.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Final

import arcticdb as adb
import pandas as pd

INDEX_NAME: Final = "date_utc"
CITATION_COLUMNS: Final = ("source", "source_url")

# A numeric column must end with one of these. Longest first, so `_twh_per_day` wins over `_twh`.
UNIT_SUFFIXES: Final = (
    "_usd_per_mmbtu",
    "_eur_per_mwh",
    "_usd_per_eur",
    "_twh_per_day",
    "_lng_1000m3",
    "_degree_days",
    "_twh",
    "_pct",
    "_c",
)


class SchemaError(ValueError):
    """A DataFrame does not follow the store conventions."""


def unit_of(column: str) -> str | None:
    """The unit suffix a column name ends with, without the leading underscore."""
    for suffix in UNIT_SUFFIXES:
        if column.endswith(suffix):
            return suffix[1:]
    return None


def validate(df: pd.DataFrame) -> None:
    """Raise SchemaError unless `df` follows the store conventions (see module docstring)."""
    index = df.index
    if not isinstance(index, pd.DatetimeIndex):
        raise SchemaError(f"index must be a DatetimeIndex, got {type(index).__name__}")
    if index.name != INDEX_NAME:
        raise SchemaError(f"index must be named {INDEX_NAME!r}, got {index.name!r}")
    if index.tz is None or str(index.tz) != "UTC":
        raise SchemaError(f"index must be tz-aware UTC, got tz={index.tz}")
    if not index.is_monotonic_increasing:
        raise SchemaError("index must be sorted ascending")
    if not index.is_unique:
        dupes = index[index.duplicated()].unique()[:5]
        raise SchemaError(f"duplicate index values: {list(dupes)}")
    missing = [c for c in CITATION_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing citation column(s): {missing}")
    no_unit = [
        str(c)
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and unit_of(str(c)) is None
    ]
    if no_unit:
        raise SchemaError(f"numeric column(s) without a unit suffix: {no_unit}")


def utc_day(day: date) -> pd.Timestamp:
    """The index value for a daily observation: 00:00 UTC on that day."""
    return pd.Timestamp(day.year, day.month, day.day, tz="UTC")


def _bound(value: date | datetime | None) -> pd.Timestamp | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        ts = pd.Timestamp(value)
        return ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    return utc_day(value)


class TimeSeriesStore:
    """Thin wrapper over an ArcticDB instance, e.g. `TimeSeriesStore("lmdb://data/arcticdb")`."""

    def __init__(self, uri: str) -> None:
        self.uri = uri
        self._arctic = adb.Arctic(uri)

    def _lib(self, library: str) -> adb.library.Library:
        return self._arctic.get_library(library, create_if_missing=True)

    def upsert(
        self, library: str, symbol: str, df: pd.DataFrame, *, prune_previous: bool = True
    ) -> int:
        """Write `df` into a symbol, replacing stored rows in df's date range. Returns row count.

        ArcticDB `update` semantics: every stored row between the first and last index of `df`
        is replaced by `df`, so re-fetching a window picks up revisions and deletions. Older
        versions are pruned by default to keep the local store small.
        """
        validate(df)
        if df.empty:
            return 0
        lib = self._lib(library)
        lib.update(symbol, df, upsert=True, prune_previous_versions=prune_previous)
        return len(df)

    def read(
        self,
        library: str,
        symbol: str,
        start: date | datetime | None = None,
        end: date | datetime | None = None,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Read a symbol, optionally limited to [start, end] (inclusive) and some columns."""
        lib = self._lib(library)
        date_range = None
        if start is not None or end is not None:
            date_range = (_bound(start), _bound(end))
        data: pd.DataFrame = lib.read(symbol, date_range=date_range, columns=columns).data
        return data

    def latest(self, library: str, symbol: str) -> pd.Timestamp | None:
        """Index value of the newest row, or None if the symbol is missing or empty."""
        lib = self._lib(library)
        if not lib.has_symbol(symbol):
            return None
        tail: pd.DataFrame = lib.tail(symbol, 1).data
        return None if tail.empty else pd.Timestamp(tail.index[-1])

    def symbols(self, library: str) -> list[str]:
        return sorted(self._lib(library).list_symbols())

    def has(self, library: str, symbol: str) -> bool:
        return bool(self._lib(library).has_symbol(symbol))
