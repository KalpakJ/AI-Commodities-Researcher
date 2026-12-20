"""Storage fill against its 5-year range: data loading and the seasonal-range maths.

Kept free of Streamlit so it can be tested and reused by the agent's tools later.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import psycopg
from psycopg import sql

RANGE_YEARS = 5
COLUMNS = ["gas_day", "full_pct", "gas_in_storage_twh", "source", "source_url"]


def load_storage(conn: psycopg.Connection[tuple[object, ...]], country: str) -> pd.DataFrame:
    """Daily fill for one country (or EU), oldest first, with its source for citations."""
    query = sql.SQL(
        "SELECT {cols} FROM storage_daily WHERE country_code = %s AND full_pct IS NOT NULL "
        "ORDER BY gas_day"
    ).format(cols=sql.SQL(", ").join(map(sql.Identifier, COLUMNS)))
    with conn.cursor() as cur:
        cur.execute(query, (country,))
        rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["gas_day"] = pd.to_datetime(df["gas_day"])
    df["full_pct"] = df["full_pct"].astype(float)
    df["gas_in_storage_twh"] = df["gas_in_storage_twh"].astype(float)
    return df


def seasonal_range(df: pd.DataFrame, year: int, years: int = RANGE_YEARS) -> pd.DataFrame:
    """One row per day of `year` with the fill that year, the year before, and the min, mean
    and max of the `years` years before it on the same calendar day.

    Columns: `gas_day`, `full_pct`, `previous_year_full_pct`, `range_min_full_pct`,
    `range_mean_full_pct`, `range_max_full_pct`. 29 Feb has no reference in most years, so its
    range is interpolated from the days either side.
    """
    days = pd.date_range(date(year, 1, 1), date(year, 12, 31), freq="D")
    by_day = df.set_index("gas_day")["full_pct"]
    out = pd.DataFrame({"gas_day": days})
    out["full_pct"] = by_day.reindex(days).to_numpy()

    def on_calendar(y: int) -> pd.Series:
        """Fill in year y, re-dated onto `year` (29 Feb dropped when `year` lacks it)."""
        idx = pd.DatetimeIndex(by_day.index)
        keep = (idx.year == y) & ~((idx.month == 2) & (idx.day == 29))
        moved = pd.DatetimeIndex(
            [pd.Timestamp(year, m, d) for m, d in zip(idx.month[keep], idx.day[keep], strict=True)]
        )
        return pd.Series(by_day.to_numpy()[keep], index=moved).reindex(days)

    out["previous_year_full_pct"] = on_calendar(year - 1).to_numpy()
    ref = pd.concat([on_calendar(y) for y in range(year - years, year)], axis=1)
    ref = ref.interpolate(limit=1, limit_area="inside")
    # Only report a range on days where every reference year has data.
    complete = ref.notna().all(axis=1)
    out["range_min_full_pct"] = ref.min(axis=1).where(complete).to_numpy()
    out["range_mean_full_pct"] = ref.mean(axis=1).where(complete).to_numpy()
    out["range_max_full_pct"] = ref.max(axis=1).where(complete).to_numpy()
    return out


@dataclass(frozen=True)
class Headline:
    """The latest stored day, compared with the 5-year mean for that calendar day."""

    gas_day: date
    full_pct: float
    gas_in_storage_twh: float | None
    vs_range_mean_pp: float | None  # percentage points above (+) or below (-) the 5-year mean
    source: str
    source_url: str


def headline(df: pd.DataFrame, ranged: pd.DataFrame) -> Headline | None:
    """Latest day of `df` that falls inside `ranged`, or None if there is none."""
    inside = df[df["gas_day"].isin(ranged["gas_day"])]
    if inside.empty:
        return None
    last = inside.iloc[-1]
    day = pd.Timestamp(last["gas_day"])
    mean = ranged.loc[ranged["gas_day"] == day, "range_mean_full_pct"].iloc[0]
    twh = last["gas_in_storage_twh"]
    return Headline(
        gas_day=day.date(),
        full_pct=float(last["full_pct"]),
        gas_in_storage_twh=None if pd.isna(twh) else float(twh),
        vs_range_mean_pp=None if pd.isna(mean) else float(last["full_pct"]) - float(mean),
        source=str(last["source"]),
        source_url=str(last["source_url"]),
    )
