from datetime import UTC, date, datetime

import httpx
import pytest

from gasdesk.ingest import openmeteo
from tests.conftest import load_fixture

NOW = datetime(2026, 12, 18, tzinfo=UTC)


@pytest.mark.parametrize(
    ("temp", "expected"), [(20.0, 0.0), (15.1, 0.0), (15.0, 3.0), (0.0, 18.0), (-5.0, 23.0)]
)
def test_hdd_eurostat(temp: float, expected: float) -> None:
    assert openmeteo.hdd(temp) == pytest.approx(expected)


def nl_rows() -> list[openmeteo.WeatherDay]:
    return openmeteo.parse(
        load_fixture("openmeteo_archive_nl.json"), "NL", "observed", "https://x.test", now=NOW
    )


def test_parse_weights_cities_and_skips_incomplete_days() -> None:
    rows = nl_rows()
    assert [r.day for r in rows] == [date(2026, 12, 10), date(2026, 12, 11)]  # 12th all null
    first, second = rows
    assert first.temperature_mean_c == pytest.approx(3.139)
    assert first.hdd_degree_days == pytest.approx(14.861)
    # Eindhoven at 16 C contributes 0 HDD, so the weighted HDD is below 18 - weighted mean.
    assert second.temperature_mean_c == pytest.approx(6.346)
    assert second.hdd_degree_days == pytest.approx(11.428)
    assert second.hdd_degree_days < 18 - second.temperature_mean_c
    assert first.cities_used == 5
    assert first.kind == "observed"
    assert first.source == "Open-Meteo"


def test_observed_request_uses_archive() -> None:
    url, params = openmeteo.request("nl", "observed", date(2025, 1, 1), date(2025, 12, 31))
    assert url == openmeteo.ARCHIVE_URL
    assert params["start_date"] == "2025-01-01"
    assert params["daily"] == "temperature_2m_mean"
    assert str(params["latitude"]).count(",") == len(openmeteo.COUNTRY_CITIES["NL"]) - 1


def test_forecast_request_includes_past_days() -> None:
    url, params = openmeteo.request("DE", "forecast")
    assert url == openmeteo.FORECAST_URL
    assert params["forecast_days"] == 16
    assert "start_date" not in params


def test_observed_request_needs_dates() -> None:
    with pytest.raises(ValueError, match="start and end"):
        openmeteo.request("DE", "observed")


def test_fetch_returns_one_response_per_city() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=load_fixture("openmeteo_archive_nl.json"))
        )
    )
    responses, url = openmeteo.fetch(
        "NL", "observed", date(2026, 12, 10), date(2026, 12, 12), client=client
    )
    assert len(responses) == 5
    assert url.startswith(openmeteo.ARCHIVE_URL + "?")
    assert "start_date=2026-12-10" in url


def test_fetch_rejects_wrong_city_count() -> None:
    body = load_fixture("openmeteo_archive_nl.json")[:2]
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    with pytest.raises(ValueError, match="one Open-Meteo response per city"):
        openmeteo.fetch("NL", "observed", date(2026, 12, 10), date(2026, 12, 12), client=client)


def test_year_chunks() -> None:
    assert openmeteo.year_chunks(date(2024, 11, 1), date(2026, 2, 3)) == [
        (date(2024, 11, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 12, 31)),
        (date(2026, 1, 1), date(2026, 2, 3)),
    ]


def test_check_flags_implausible_temperature() -> None:
    rows = nl_rows()
    rows[0] = rows[0].model_copy(update={"temperature_mean_c": 60.0})
    issues = openmeteo.check(rows, None, None, date(2026, 12, 18))
    assert [(i.check, i.severity) for i in issues] == [("range:temperature_mean_c", "error")]


def test_check_warns_on_gaps_beyond_archive_lag() -> None:
    issues = openmeteo.check(nl_rows(), date(2026, 12, 9), date(2026, 12, 11), date(2026, 12, 30))
    assert [(i.check, i.severity) for i in issues] == [("no_gaps", "warning")]
