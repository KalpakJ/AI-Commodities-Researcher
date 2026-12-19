from datetime import UTC, date, datetime
from typing import Any

import httpx
import pytest

from gasdesk.ingest import gie
from tests.conftest import load_fixture

START, END = date(2026, 12, 14), date(2026, 12, 16)
TODAY = date(2026, 12, 18)
NOW = datetime(2026, 12, 18, 20, tzinfo=UTC)


def agsi_client(seen: list[httpx.Request]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        page = request.url.params["page"]
        return httpx.Response(200, json=load_fixture(f"agsi_de_page{page}.json"))

    return httpx.Client(transport=httpx.MockTransport(handler))


def storage_rows() -> list[gie.StorageDay]:
    raw = load_fixture("agsi_de_page1.json")["data"] + load_fixture("agsi_de_page2.json")["data"]
    return gie.parse_storage(raw, "DE", START, END, now=NOW)


def test_fetch_follows_pages_and_sends_key(no_sleep: list[float]) -> None:
    seen: list[httpx.Request] = []
    raw = gie.fetch(
        "agsi", "de", START, END, api_key="k3y", client=agsi_client(seen), sleep=no_sleep.append
    )
    assert len(raw) == 3
    assert [r.url.params["page"] for r in seen] == ["1", "2"]
    first = seen[0]
    assert first.headers["x-key"] == "k3y"
    assert first.url.params["country"] == "DE"
    assert first.url.params["from"] == "2026-12-14"
    assert first.url.params["to"] == "2026-12-16"
    assert first.url.params["size"] == "300"
    assert no_sleep == [gie.MIN_SECONDS_BETWEEN_CALLS]  # paced between pages


def test_eu_aggregate_uses_type_param() -> None:
    url = httpx.URL(gie.source_url("alsi", "EU", START, END))
    assert url.host == "alsi.gie.eu"
    assert url.params["type"] == "eu"
    assert "country" not in url.params


def test_source_url_has_no_key_or_paging() -> None:
    url = gie.source_url("agsi", "DE", START, END)
    assert url == "https://agsi.gie.eu/api?from=2026-12-14&to=2026-12-16&country=DE"


def test_fetch_rejects_unexpected_body(no_sleep: list[float]) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"error": "bad key"}))
    )
    with pytest.raises(ValueError, match="unexpected agsi response"):
        gie.fetch("agsi", "DE", START, END, api_key="x", client=client, sleep=no_sleep.append)


def test_parse_storage_converts_units() -> None:
    rows = storage_rows()
    assert [r.gas_day for r in rows] == [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)]
    latest = rows[-1]
    assert latest.country_code == "DE"
    assert latest.gas_in_storage_twh == pytest.approx(176.4321)
    assert latest.working_gas_volume_twh == pytest.approx(251.387)
    assert latest.full_pct == pytest.approx(70.18)
    assert latest.withdrawal_twh == pytest.approx(1.3852)  # 1385.2 GWh/d
    assert latest.injection_twh == pytest.approx(0.0124)
    assert latest.withdrawal_capacity_twh_per_day == pytest.approx(10.5287)
    assert latest.gas_day_start_utc == datetime(2026, 12, 16, 5, tzinfo=UTC)
    assert latest.status == "C"
    assert latest.source == "GIE AGSI+"
    assert latest.source_url.startswith("https://agsi.gie.eu/api?")
    assert latest.ingested_at_utc == NOW


def test_parse_storage_dash_is_missing() -> None:
    assert storage_rows()[0].injection_twh is None


def test_parse_storage_drops_days_outside_window() -> None:
    raw = load_fixture("agsi_de_page1.json")["data"]
    rows = gie.parse_storage(raw, "DE", date(2026, 12, 16), date(2026, 12, 16), now=NOW)
    assert [r.gas_day for r in rows] == [date(2026, 12, 16)]


def test_parse_lng_nested_stocks() -> None:
    rows = gie.parse_lng(load_fixture("alsi_eu.json")["data"], "EU", START, END, now=NOW)
    assert len(rows) == 2
    latest = rows[-1]
    assert latest.country_code == "EU"
    assert latest.send_out_twh == pytest.approx(2.1558)
    assert latest.inventory_twh == pytest.approx(31.7504)
    assert latest.inventory_lng_1000m3 == pytest.approx(4812.3)
    assert latest.dtmi_twh == pytest.approx(60.192)
    assert latest.dtrs_twh_per_day == pytest.approx(6.65)
    assert latest.source == "GIE ALSI"


def test_clean_storage_has_no_errors() -> None:
    issues = gie.check_storage(storage_rows(), START, END, TODAY)
    assert [i for i in issues if i.severity == "error"] == []


def _with(row: gie.StorageDay, **changes: Any) -> gie.StorageDay:
    return row.model_copy(update=changes)


def test_check_storage_flags_negative_and_overfull() -> None:
    rows = storage_rows()
    rows[0] = _with(rows[0], withdrawal_twh=-1.0)
    rows[1] = _with(rows[1], gas_in_storage_twh=400.0)
    checks = {i.check for i in gie.check_storage(rows, START, END, TODAY) if i.severity == "error"}
    assert checks == {"range:withdrawal_twh", "storage_within_capacity"}


def test_check_storage_flags_duplicates() -> None:
    rows = storage_rows()
    issues = gie.check_storage([*rows, rows[0]], START, END, TODAY)
    assert "unique_key" in {i.check for i in issues if i.severity == "error"}


def test_check_storage_warns_on_gaps() -> None:
    rows = storage_rows()
    del rows[1]
    issues = gie.check_storage(rows, START, END, date(2027, 1, 30))
    assert [(i.check, i.severity) for i in issues] == [("no_gaps", "warning")]


def test_check_storage_warns_when_stale() -> None:
    rows = storage_rows()[:1]  # newest day 14 Dec, asked up to 16 Dec on 18 Dec
    issues = gie.check_storage(rows, date(2026, 12, 14), END, TODAY)
    assert ("fresh", "warning") in {(i.check, i.severity) for i in issues}


def test_check_storage_warns_on_no_rows() -> None:
    issues = gie.check_storage([], START, END, TODAY)
    assert [(i.check, i.severity) for i in issues] == [("non_empty", "warning")]


def test_check_lng_flags_negative_send_out() -> None:
    rows = gie.parse_lng(load_fixture("alsi_eu.json")["data"], "EU", START, END, now=NOW)
    rows[0] = rows[0].model_copy(update={"send_out_twh": -0.5})
    assert "range:send_out_twh" in {i.check for i in gie.check_lng(rows, START, END, TODAY)}
