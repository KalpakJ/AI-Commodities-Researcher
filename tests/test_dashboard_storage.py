from datetime import date

import pandas as pd
import psycopg
import pytest

from gasdesk.dashboard.storage import headline, load_storage, seasonal_range
from gasdesk.ingest import gie
from gasdesk.store import postgres
from tests.conftest import load_fixture
from tests.test_store_postgres import END, NOW, START


def frame(days: pd.DatetimeIndex, values: list[float] | float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gas_day": days,
            "full_pct": values,
            "gas_in_storage_twh": 500.0,
            "source": "GIE AGSI+",
            "source_url": "https://agsi.gie.eu/api?country=EU",
        }
    )


def yearly(values: dict[int, float]) -> pd.DataFrame:
    """Each year flat at its own fill, so min/mean/max are easy to read off."""
    parts = []
    for year, v in values.items():
        days = pd.date_range(date(year, 1, 1), date(year, 12, 31), freq="D")
        parts.append(frame(days, v))
    return pd.concat(parts, ignore_index=True)


def test_range_uses_the_five_years_before() -> None:
    df = yearly({2020: 99.0, 2021: 10.0, 2022: 20.0, 2023: 30.0, 2024: 40.0, 2025: 50.0})
    out = seasonal_range(df, 2026)
    assert len(out) == 365
    row = out.iloc[100]
    assert row["range_min_full_pct"] == 10.0
    assert row["range_max_full_pct"] == 50.0
    assert row["range_mean_full_pct"] == pytest.approx(30.0)
    assert row["previous_year_full_pct"] == 50.0
    assert pd.isna(row["full_pct"])  # no 2026 data in this frame


def test_range_is_missing_where_a_reference_year_is_missing() -> None:
    df = yearly({2022: 20.0, 2023: 30.0, 2024: 40.0, 2025: 50.0})
    out = seasonal_range(df, 2026)
    assert out["range_mean_full_pct"].isna().all()
    assert out["previous_year_full_pct"].notna().all()


def test_leap_day_range_is_interpolated() -> None:
    days = pd.date_range(date(2023, 1, 1), date(2027, 12, 31), freq="D")
    df = frame(days, [float(d.dayofyear) for d in days])
    out = seasonal_range(df, 2028)
    feb = out.set_index("gas_day").loc["2028-02-28":"2028-03-01", "range_mean_full_pct"]
    # 28 Feb is day 59 and 1 Mar is day 60 or 61 (2024 is a leap year): 29 Feb sits between.
    assert feb.iloc[0] < feb.iloc[1] < feb.iloc[2]


def test_leap_year_data_maps_onto_a_normal_year() -> None:
    df = yearly({2021: 10.0, 2022: 20.0, 2023: 30.0, 2024: 40.0, 2025: 50.0})
    out = seasonal_range(df, 2026).set_index("gas_day")
    assert out.loc["2026-03-01", "range_mean_full_pct"] == pytest.approx(30.0)
    assert out.loc["2026-12-31", "range_mean_full_pct"] == pytest.approx(30.0)


def test_headline_compares_latest_day_with_the_mean() -> None:
    df = yearly({2021: 10.0, 2022: 20.0, 2023: 30.0, 2024: 40.0, 2025: 50.0})
    current = frame(pd.date_range(date(2026, 1, 1), date(2026, 12, 15), freq="D"), 42.5)
    df = pd.concat([df, current], ignore_index=True)
    head = headline(df, seasonal_range(df, 2026))
    assert head is not None
    assert head.gas_day == date(2026, 12, 15)
    assert head.full_pct == 42.5
    assert head.vs_range_mean_pp == pytest.approx(12.5)
    assert head.gas_in_storage_twh == 500.0
    assert head.source == "GIE AGSI+"


def test_headline_is_none_without_data_in_the_year() -> None:
    df = yearly({2021: 10.0})
    assert headline(df, seasonal_range(df, 2026)) is None


@pytest.mark.integration
def test_load_storage_reads_one_country(
    conn: psycopg.Connection[tuple[object, ...]],
) -> None:
    raw = load_fixture("agsi_de_page1.json")["data"] + load_fixture("agsi_de_page2.json")["data"]
    postgres.upsert(conn, gie.parse_storage(raw, "DE", START, END, now=NOW))
    df = load_storage(conn, "DE")
    assert list(df["gas_day"]) == list(pd.date_range(START, END, freq="D"))
    assert df["full_pct"].dtype == float
    assert (df["source"] == "GIE AGSI+").all()
    assert load_storage(conn, "FR").empty
