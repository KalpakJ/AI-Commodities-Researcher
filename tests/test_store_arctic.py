from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from gasdesk.store.arctic import (
    INDEX_NAME,
    SchemaError,
    TimeSeriesStore,
    unit_of,
    utc_day,
    validate,
)


def frame(days: list[str], prices: list[float], src: str = "Test") -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(days).tz_localize("UTC"), name=INDEX_NAME)
    return pd.DataFrame(
        {"price_eur_per_mwh": prices, "source": src, "source_url": "https://example.test"},
        index=index,
    )


@pytest.fixture
def store(tmp_path: Path) -> TimeSeriesStore:
    return TimeSeriesStore(f"lmdb://{tmp_path.as_posix()}/arctic")


def test_upsert_then_read_round_trip(store: TimeSeriesStore) -> None:
    df = frame(["2026-12-14", "2026-12-15"], [30.0, 31.0])
    assert store.upsert("prices", "ttf", df) == 2
    got = store.read("prices", "ttf")
    pd.testing.assert_frame_equal(got, df)
    assert isinstance(got.index, pd.DatetimeIndex)
    assert str(got.index.tz) == "UTC"


def test_upsert_replaces_overlapping_window(store: TimeSeriesStore) -> None:
    store.upsert("prices", "ttf", frame(["2026-12-14", "2026-12-15", "2026-12-16"], [1, 2, 3.0]))
    store.upsert("prices", "ttf", frame(["2026-12-16", "2026-12-17"], [9.0, 10.0], "Rev"))
    got = store.read("prices", "ttf")
    assert got["price_eur_per_mwh"].tolist() == [1.0, 2.0, 9.0, 10.0]
    assert got["source"].tolist() == ["Test", "Test", "Rev", "Rev"]


def test_read_date_range_is_inclusive(store: TimeSeriesStore) -> None:
    store.upsert("prices", "ttf", frame(["2026-12-14", "2026-12-15", "2026-12-16"], [1, 2, 3.0]))
    got = store.read("prices", "ttf", start=date(2026, 12, 15), end=date(2026, 12, 16))
    assert got["price_eur_per_mwh"].tolist() == [2.0, 3.0]


def test_latest_and_symbols(store: TimeSeriesStore) -> None:
    assert store.latest("prices", "ttf") is None
    store.upsert("prices", "ttf", frame(["2026-12-14", "2026-12-15"], [1.0, 2.0]))
    assert store.latest("prices", "ttf") == utc_day(date(2026, 12, 15))
    assert store.symbols("prices") == ["ttf"]
    assert store.has("prices", "ttf")


def test_empty_frame_writes_nothing(store: TimeSeriesStore) -> None:
    assert store.upsert("prices", "ttf", frame([], [])) == 0
    assert not store.has("prices", "ttf")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.tz_convert("Europe/Amsterdam"), "UTC"),
        (lambda df: df.rename_axis("day"), "named"),
        (lambda df: df.iloc[::-1], "sorted"),
        (lambda df: pd.concat([df, df.iloc[:1]]).sort_index(), "duplicate"),
        (lambda df: df.drop(columns="source_url"), "citation"),
        (lambda df: df.rename(columns={"price_eur_per_mwh": "price"}), "unit suffix"),
        (lambda df: df.reset_index(), "DatetimeIndex"),
    ],
)
def test_validate_rejects(mutate: object, message: str) -> None:
    df = frame(["2026-12-14", "2026-12-15"], [1.0, 2.0])
    with pytest.raises(SchemaError, match=message):
        validate(mutate(df))  # type: ignore[operator]


def test_unit_of_prefers_longest_suffix() -> None:
    assert unit_of("capacity_twh_per_day") == "twh_per_day"
    assert unit_of("flow_twh") == "twh"
    assert unit_of("price") is None
