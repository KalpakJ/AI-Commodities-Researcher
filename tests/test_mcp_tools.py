"""Data tools that need no Postgres: argument handling, citations and the ArcticDB price tool."""

from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from gasdesk.mcp_server import tools
from gasdesk.store.arctic import TimeSeriesStore

TODAY = date(2026, 12, 18)


def query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlparse(url).query)


def test_window_defaults_to_last_30_days() -> None:
    assert tools.window(None, None, TODAY) == (date(2026, 11, 19), TODAY)
    assert tools.window(None, date(2026, 1, 30), TODAY) == (date(2026, 1, 1), date(2026, 1, 30))


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (date(2026, 12, 10), date(2026, 12, 1), "after"),
        (date(2024, 1, 1), date(2026, 1, 1), "longer than"),
    ],
)
def test_window_rejects_bad_ranges(start: date, end: date, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        tools.window(start, end, TODAY)


@pytest.mark.parametrize(("raw", "code"), [("de", "DE"), (" eu ", "EU"), ("UK", "GB")])
def test_country_code(raw: str, code: str) -> None:
    assert tools.country_code(raw) == code


@pytest.mark.parametrize("raw", ["Germany", "D", "D1", ""])
def test_country_code_rejects(raw: str) -> None:
    with pytest.raises(ValueError, match="2-letter"):
        tools.country_code(raw)


def test_cite_spans_each_dataset() -> None:
    days = [date(2026, 12, 3), date(2026, 12, 1), date(2026, 12, 2)]
    got = tools.cite(days, ["A", "A", "B"], lambda a, b: f"https://x.test/{a}/{b}")
    assert got == [
        tools.Citation(
            dataset="A",
            first_date=date(2026, 12, 1),
            last_date=date(2026, 12, 3),
            url="https://x.test/2026-12-01/2026-12-03",
        ),
        tools.Citation(
            dataset="B",
            first_date=date(2026, 12, 2),
            last_date=date(2026, 12, 2),
            url="https://x.test/2026-12-02/2026-12-02",
        ),
    ]


def test_ttf_prices_with_citation(price_store: TimeSeriesStore) -> None:
    result = tools.get_prices(
        price_store, "ttf", date(2026, 12, 16), date(2026, 12, 20), today=TODAY
    )
    assert [(p.date, p.price_eur_per_mwh) for p in result.data] == [
        (date(2026, 12, 16), 31.2),
        (date(2026, 12, 17), 29.8),
    ]
    assert result.data[0].price_usd_per_mmbtu is None
    [citation] = result.source
    assert citation.dataset == "Yahoo Finance TTF=F"
    assert (citation.first_date, citation.last_date) == (date(2026, 12, 16), date(2026, 12, 17))
    assert citation.url.startswith("https://query1.finance.yahoo.com/v8/finance/chart/TTF=F?")
    assert query(citation.url)["period1"] == [str(1797379200)]  # 2026-12-16 00:00 UTC


def test_henry_hub_cites_fx_only_for_converted_days(price_store: TimeSeriesStore) -> None:
    result = tools.get_prices(
        price_store, "henry_hub", date(2026, 12, 15), date(2026, 12, 16), today=TODAY
    )
    assert [p.price_eur_per_mwh for p in result.data] == [11.2, None]  # NaN becomes null
    assert [p.price_usd_per_mmbtu for p in result.data] == [3.5, 3.6]
    eia, fx = result.source
    assert eia.dataset == "EIA RNGWHHD"
    assert query(eia.url)["start"] == ["2026-12-15"]
    assert query(eia.url)["end"] == ["2026-12-16"]
    assert "api_key" not in query(eia.url)
    assert fx.dataset.startswith("FRED DEXUSEU")
    assert (fx.first_date, fx.last_date) == (date(2026, 12, 15), date(2026, 12, 15))


def test_imf_window_snaps_to_month_start(price_store: TimeSeriesStore) -> None:
    result = tools.get_prices(
        price_store, "imf", date(2026, 10, 15), date(2026, 12, 1), today=TODAY
    )
    assert [p.date for p in result.data] == [date(2026, 10, 1)]
    datasets = [c.dataset for c in result.source]
    assert datasets == ["FRED PNGASEUUSDM", tools._FX_MONTHLY]


def test_prices_outside_stored_range_say_what_is_stored(price_store: TimeSeriesStore) -> None:
    with pytest.raises(tools.NoData, match=r"stored: 2026-12-15 to 2026-12-17"):
        tools.get_prices(price_store, "ttf", date(2026, 1, 1), date(2026, 1, 31), today=TODAY)


def test_prices_missing_symbol(tmp_path: Path) -> None:
    empty = TimeSeriesStore(f"lmdb://{tmp_path.as_posix()}/empty")
    with pytest.raises(tools.NoData, match="ttf_front_month is missing"):
        tools.get_prices(empty, "ttf", None, None, today=TODAY)
