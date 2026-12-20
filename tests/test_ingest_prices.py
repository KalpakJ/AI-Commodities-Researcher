from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from gasdesk import cli
from gasdesk.config import Settings
from gasdesk.ingest import prices
from gasdesk.ingest.quality import QualityError
from gasdesk.store.arctic import TimeSeriesStore, utc_day, validate
from tests.conftest import load_fixture

START, END = date(2026, 12, 14), date(2026, 12, 18)
TODAY = date(2026, 12, 18)
NOW = datetime(2026, 12, 18, 20, tzinfo=UTC)


def price_client(overrides: dict[str, Any] | None = None) -> httpx.Client:
    """Serves the fixtures by host and series; `overrides` replaces a fixture by name."""
    overrides = overrides or {}

    def body(name: str) -> Any:
        return overrides.get(name) or load_fixture(name)

    def handler(request: httpx.Request) -> httpx.Response:
        host, params = request.url.host, request.url.params
        if host == "query1.finance.yahoo.com":
            return httpx.Response(200, json=body("yahoo_ttf.json"))
        if host == "api.eia.gov":
            return httpx.Response(200, json=body("eia_henry_hub.json"))
        if host == "api.stlouisfed.org":
            return httpx.Response(200, json=body(f"fred_{params['series_id'].lower()}.json"))
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


class FrameSink:
    def __init__(self) -> None:
        self.frames: dict[str, pd.DataFrame] = {}

    def __call__(self, symbol: str, df: pd.DataFrame) -> int:
        validate(df)
        self.frames[symbol] = df
        return len(df)


def run(series: list[prices.Series], client: httpx.Client | None = None) -> FrameSink:
    sink = FrameSink()
    cli.ingest_prices(
        series,
        START,
        END,
        eia_key="eia",
        fred_key="fred",
        client=client or price_client(),
        write=sink,
        today=TODAY,
        sleep=lambda s: None,
    )
    return sink


def test_unit_conversion() -> None:
    # 10 USD/MMBtu at 1.17 USD/EUR = 10 / 0.29307107 / 1.17 EUR/MWh
    assert prices.usd_mmbtu_to_eur_mwh(10.0, 1.17) == pytest.approx(29.1636, abs=1e-4)


def test_ttf_drops_null_close_and_todays_live_bar() -> None:
    df = run(["ttf"]).frames["ttf_front_month"]
    assert [ts.date() for ts in df.index] == [date(2026, 12, d) for d in (14, 15, 16)]
    assert df["price_eur_per_mwh"].tolist() == [28.415, 28.9, 29.6]
    assert df["source"].iloc[0].startswith("Yahoo Finance TTF=F")
    assert "period1=" in df["source_url"].iloc[0]


def test_ttf_in_wrong_currency_is_rejected() -> None:
    bad = load_fixture("yahoo_ttf.json")
    bad["chart"]["result"][0]["meta"]["currency"] = "USD"
    with pytest.raises(QualityError, match=r"\[unit\]"):
        run(["ttf"], price_client({"yahoo_ttf.json": bad}))


def test_henry_hub_converted_with_same_day_fx() -> None:
    df = run(["henry_hub"]).frames["henry_hub_spot"]
    assert df["price_usd_per_mmbtu"].tolist() == [3.95, 4.02, 3.88, 3.91, 3.84]
    first = df.loc[utc_day(date(2026, 12, 14))]
    assert first["fx_rate_usd_per_eur"] == 1.1688
    assert first["price_eur_per_mwh"] == pytest.approx(3.95 / 0.29307107 / 1.1688, abs=1e-4)
    # 16 Dec has no FX print ('.'), so the 15 Dec rate is carried forward.
    assert df.loc[utc_day(date(2026, 12, 16)), "fx_rate_usd_per_eur"] == 1.1710
    assert "api_key" not in df["source_url"].iloc[0]
    assert df["fx_source_url"].iloc[0] == "https://fred.stlouisfed.org/series/DEXUSEU"


def test_eia_paging(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = load_fixture("eia_henry_hub.json")["response"]["data"]
    offsets = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        offsets.append(offset)
        page = rows[offset : offset + 2]
        return httpx.Response(200, json={"response": {"total": "5", "data": page}})

    monkeypatch.setattr(prices, "EIA_PAGE_LENGTH", 2)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    got, url = prices.fetch_eia(
        "RNGWHHD", START, END, api_key="k", client=client, sleep=lambda s: None
    )
    assert len(got) == 5
    assert offsets == [0, 2, 4]
    assert "api_key" not in url


def test_eia_wrong_units_rejected() -> None:
    bad = load_fixture("eia_henry_hub.json")
    for r in bad["response"]["data"]:
        r["units"] = "$/MCF"
    with pytest.raises(QualityError, match=r"\$/MMBTU"):
        run(["henry_hub"], price_client({"eia_henry_hub.json": bad}))


def test_fx_written_only_inside_window() -> None:
    df = run(["fx"]).frames["fx_usd_per_eur"]
    assert df.index.min() == utc_day(START)
    assert df["rate_usd_per_eur"].tolist() == [1.1688, 1.1710, 1.1695, 1.1720]


def test_imf_monthly_converted() -> None:
    df = run(["imf"]).frames["eu_gas_imf_monthly"]
    assert list(df.index) == [utc_day(date(2026, 10, 1)), utc_day(date(2026, 11, 1))]
    assert df["price_eur_per_mwh"].iloc[1] == pytest.approx(10.05 / 0.29307107 / 1.1625, 1e-4)


def test_empty_windows_still_match_the_store_schema(tmp_path: Path) -> None:
    """A window with no observations (the IMF series lags ~2 months) is a valid, empty batch."""
    now = datetime(2026, 12, 20, tzinfo=UTC)
    frames = [
        prices.imf_frame([], [], "u", "fx", now),
        prices.henry_hub_frame([], [], "u", "fx", now),
        prices.ttf_frame([], "u", now),
        prices.fx_frame([], "u", now),
    ]
    store = TimeSeriesStore(f"lmdb://{tmp_path.as_posix()}/arctic?map_size=50MB")
    for df in frames:
        validate(df)
        assert store.upsert(prices.LIBRARY, "eu_gas_imf_monthly", df) == 0


def test_fx_on_does_not_carry_rates_too_far() -> None:
    fx = [prices.Observation(date(2026, 12, 1), 1.1)]
    assert prices.fx_on(fx, [date(2026, 11, 30), date(2026, 12, 6), date(2026, 12, 7)]) == [
        None,
        1.1,
        None,
    ]


def test_check_prices_flags_gaps_jumps_and_staleness() -> None:
    days = [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 5)]
    df = prices.ttf_frame(
        [prices.Observation(d, v) for d, v in zip(days, [30.0, 30.5, 45.0], strict=True)],
        "https://example.test",
        NOW,
    )
    # Asked for 2..12 Nov on 13 Nov, but the source stopped at 5 Nov.
    issues = prices.check_prices(
        "ttf_front_month", df, days[0], date(2026, 11, 12), date(2026, 11, 13)
    )
    checks = {i.check: i for i in issues}
    assert "2 missing weekday(s)" in checks["no_gaps"].message
    assert "2026-11-04" in checks["no_gaps"].message
    assert "2026-11-05" in checks["daily_move"].message
    assert "fresh" in checks
    assert all(i.severity == "warning" for i in issues)


def test_check_prices_rejects_unit_errors() -> None:
    df = prices.ttf_frame([prices.Observation(START, 0.03)], "https://example.test", NOW)
    issues = prices.check_prices("ttf_front_month", df, START, START, TODAY)
    assert [i.severity for i in issues if i.check.startswith("range")] == ["error"]


def test_prices_round_trip_through_arctic(tmp_path: Path) -> None:
    store = TimeSeriesStore(f"lmdb://{tmp_path.as_posix()}/arctic")

    def write(symbol: str, df: pd.DataFrame) -> int:
        return store.upsert(prices.LIBRARY, symbol, df)

    n = cli.ingest_prices(
        list(prices.ALL_SERIES),
        START,
        END,
        eia_key="eia",
        fred_key="fred",
        client=price_client(),
        write=write,
        today=TODAY,
        sleep=lambda s: None,
    )
    assert n == 4 + 3 + 5 + 2
    assert store.symbols(prices.LIBRARY) == [
        "eu_gas_imf_monthly",
        "fx_usd_per_eur",
        "henry_hub_spot",
        "ttf_front_month",
    ]
    got = store.read(prices.LIBRARY, "henry_hub_spot", start=date(2026, 12, 17))
    assert got["price_usd_per_mmbtu"].tolist() == [3.91, 3.84]


def test_missing_keys_listed() -> None:
    settings = Settings(_env_file=None, eia_api_key=None, fred_api_key=None)
    assert cli.price_keys_missing(["ttf"], settings) == []
    assert cli.price_keys_missing(["henry_hub"], settings) == [
        "GASDESK_FRED_API_KEY",
        "GASDESK_EIA_API_KEY",
    ]


def test_cli_prices_without_keys_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("GASDESK_EIA_API_KEY", "GASDESK_FRED_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cli, "Settings", lambda: Settings(_env_file=None))
    assert cli.main(["ingest", "prices", "--start", "2026-12-01", "--dry-run"]) == 2


def test_series_argument() -> None:
    args = cli.build_parser().parse_args(
        ["ingest", "prices", "--start", "2020-01-01", "--series", "henry_hub,TTF"]
    )
    assert args.series == ["ttf", "henry_hub"]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ingest", "prices", "--series", "brent"])
