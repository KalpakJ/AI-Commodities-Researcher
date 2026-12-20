"""Streamlit demo: gas storage fill against its 5-year range.

Run with `uv run streamlit run src/gasdesk/dashboard/app.py` (Postgres must be up).
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

from gasdesk.cli import DEFAULT_COUNTRIES
from gasdesk.config import Settings
from gasdesk.dashboard.storage import RANGE_YEARS, headline, load_storage, seasonal_range
from gasdesk.ingest.common import utc_now
from gasdesk.store import postgres

COUNTRY_NAMES = {
    "EU": "EU",
    "DE": "Germany",
    "NL": "Netherlands",
    "FR": "France",
    "IT": "Italy",
    "AT": "Austria",
    "GB": "United Kingdom",
}
# Reference categorical slots 1 and 2, plus a neutral for the 5-year statistics.
THIS_YEAR_COLOR = "#257de0"
LAST_YEAR_COLOR = "#f47230"
RANGE_COLOR = "#8c8c8c"


@st.cache_data(ttl=3600, show_spinner="Loading storage from Postgres...")
def cached_storage(database_url: str, country: str) -> pd.DataFrame:
    with postgres.connect(database_url) as conn:
        return load_storage(conn, country)


def storage_chart(ranged: pd.DataFrame, year: int) -> alt.LayerChart:
    first = year - RANGE_YEARS
    labels = {
        "full_pct": str(year),
        "previous_year_full_pct": str(year - 1),
        "range_mean_full_pct": f"{first}-{year - 1} average",
    }
    lines = ranged.melt(
        id_vars="gas_day", value_vars=list(labels), var_name="series", value_name="pct"
    ).dropna()
    lines["series"] = lines["series"].map(labels)
    order = list(labels.values())
    color = alt.Color(
        "series:N",
        title=None,
        scale=alt.Scale(domain=order, range=[THIS_YEAR_COLOR, LAST_YEAR_COLOR, RANGE_COLOR]),
        legend=alt.Legend(orient="top"),
    )
    x = alt.X("gas_day:T", title=None, axis=alt.Axis(format="%b", tickCount="month"))
    y_scale = alt.Scale(domain=[0, 100])

    band = (
        alt.Chart(ranged.dropna(subset=["range_min_full_pct"]))
        .mark_area(color=RANGE_COLOR, opacity=0.25)
        .encode(
            x=x,
            y=alt.Y("range_min_full_pct:Q", title="Storage full (%)", scale=y_scale),
            y2="range_max_full_pct:Q",
        )
    )
    line = (
        alt.Chart(lines)
        .mark_line(strokeWidth=2)
        .encode(
            x=x,
            y=alt.Y("pct:Q", scale=y_scale),
            color=color,
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [5, 4]]),
                legend=None,
            ),
        )
    )
    # Crosshair: a rule on the nearest day with every value in the tooltip.
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["gas_day"], empty=False)
    tooltip = [
        alt.Tooltip("gas_day:T", title="Day", format="%d %b"),
        alt.Tooltip("full_pct:Q", title=str(year), format=".1f"),
        alt.Tooltip("previous_year_full_pct:Q", title=str(year - 1), format=".1f"),
        alt.Tooltip("range_mean_full_pct:Q", title=f"{RANGE_YEARS}-yr average", format=".1f"),
        alt.Tooltip("range_min_full_pct:Q", title=f"{RANGE_YEARS}-yr min", format=".1f"),
        alt.Tooltip("range_max_full_pct:Q", title=f"{RANGE_YEARS}-yr max", format=".1f"),
    ]
    rule = (
        alt.Chart(ranged)
        .mark_rule(color=RANGE_COLOR)
        .encode(
            x=x,
            opacity=alt.condition(nearest, alt.value(0.6), alt.value(0)),
            tooltip=tooltip,
        )
        .add_params(nearest)
    )
    return alt.LayerChart(layer=[band, line, rule], height=420)


def main() -> None:
    st.set_page_config(page_title="GasDesk: storage", layout="wide")
    st.title("Gas storage against the 5-year range")
    st.caption(
        "How full gas storage is, compared with the same calendar day in each of the "
        f"previous {RANGE_YEARS} years. Storage fills from April to October and is drawn down "
        "over winter, so the gap to the range shows how tight the market is."
    )

    this_year = utc_now().year
    left, right, _ = st.columns([1, 1, 3])
    country = left.selectbox(
        "Country",
        DEFAULT_COUNTRIES["storage"],
        format_func=lambda c: COUNTRY_NAMES.get(c, c),
    )
    year = right.selectbox("Year", list(range(this_year, this_year - 10, -1)))

    settings = Settings()
    try:
        df = cached_storage(settings.database_url, country)
    except psycopg.OperationalError as exc:
        st.error(f"Cannot reach Postgres ({exc}). Start it with `docker compose up -d`.")
        return
    if df.empty:
        st.warning(f"No storage data for {country}. Run `uv run gasdesk ingest storage`.")
        return

    ranged = seasonal_range(df, year)
    head = headline(df, ranged)
    if head is not None:
        a, b, c = st.columns(3)
        a.metric(f"Full on {head.gas_day:%d %b %Y}", f"{head.full_pct:.1f}%")
        if head.vs_range_mean_pp is not None:
            b.metric(
                f"vs {RANGE_YEARS}-year average",
                f"{head.vs_range_mean_pp:+.1f} pp",
                help="Percentage points above or below the average fill on the same day "
                f"in {year - RANGE_YEARS} to {year - 1}.",
            )
        if head.gas_in_storage_twh is not None:
            c.metric("Gas in storage", f"{head.gas_in_storage_twh:,.0f} TWh")

    st.altair_chart(storage_chart(ranged, year), width="stretch")
    st.caption(
        f"Shaded band: lowest to highest fill on that day in {year - RANGE_YEARS} to "
        f"{year - 1}. Dashed line: their average."
    )
    if head is not None:
        st.caption(f"Source: {head.source}, gas day {head.gas_day:%Y-%m-%d}, {head.source_url}")

    with st.expander("Data table"):
        st.dataframe(ranged.dropna(how="all", subset=ranged.columns[1:]), hide_index=True)


if __name__ == "__main__":
    main()
