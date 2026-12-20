from datetime import UTC, date, datetime
from typing import Any

import httpx
import pytest

from gasdesk import cli
from gasdesk.ingest import entsog
from gasdesk.ingest.quality import QualityError
from tests.conftest import load_fixture
from tests.test_cli import Sink

START, END = date(2026, 12, 14), date(2026, 12, 16)
TODAY = date(2026, 12, 18)
NOW = datetime(2026, 12, 18, 20, tzinfo=UTC)


def raw() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = load_fixture("entsog_de.json")["aggregatedData"]
    return records


def client_for(body: Any, status: int = 200) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))


def test_parse_converts_kwh_to_twh_and_classifies_adjacent_systems() -> None:
    rows, units = entsog.parse(raw(), "DE", START, END, now=NOW)
    assert units == {"kWh/d"}
    assert len(rows) == 15
    norway = next(
        r for r in rows if r.gas_day == START and r.adjacent_system_key == "TransmissionNO-GASSCO"
    )
    assert norway.physical_flow_twh == pytest.approx(0.948)
    assert norway.direction == "entry"
    assert norway.adjacent_kind == "transmission"
    assert norway.gas_day_start_utc == datetime(2026, 12, 14, 5, tzinfo=UTC)
    assert norway.source == "ENTSOG"
    assert "countryKey=DE" in norway.source_url
    assert {r.adjacent_kind for r in rows} == {"transmission", "lng", "storage", "distribution"}


def test_net_pipeline_imports_from_rows() -> None:
    rows, _ = entsog.parse(raw(), "DE", START, END, now=NOW)
    day = [r for r in rows if r.gas_day == START and r.adjacent_kind == "transmission"]
    net = sum((r.physical_flow_twh or 0) * (1 if r.direction == "entry" else -1) for r in day)
    assert net == pytest.approx(0.948 - 0.402)


@pytest.mark.parametrize(
    ("period_from", "expected"),
    [
        (datetime.fromisoformat("2026-12-14T06:00:00+01:00"), date(2026, 12, 14)),
        (datetime.fromisoformat("2026-12-14T05:00:00+00:00"), date(2026, 12, 14)),
        (datetime.fromisoformat("2026-07-01T04:00:00+00:00"), date(2026, 7, 1)),
        (datetime.fromisoformat("2026-12-14T05:59:00+01:00"), date(2026, 12, 13)),
        (datetime.fromisoformat("2026-12-14T06:00:00"), date(2026, 12, 14)),  # naive: Brussels
    ],
)
def test_gas_day_of(period_from: datetime, expected: date) -> None:
    assert entsog.gas_day_of(period_from) == expected


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("TransmissionNO-GASSCO", "transmission"),
        ("LNG", "lng"),
        ("Storage", "storage"),
        ("UGS", "storage"),
        ("Final Consumers", "final_consumers"),
        ("Production", "production"),
        ("", "other"),
        (None, "other"),
    ],
)
def test_adjacent_kind(key: str | None, kind: str) -> None:
    assert entsog.adjacent_kind(key) == kind


def test_chunks_split_long_backfills() -> None:
    parts = entsog.chunks(date(2026, 1, 1), date(2026, 3, 5))
    assert parts[0] == (date(2026, 1, 1), date(2026, 1, 31))
    assert parts[-1][1] == date(2026, 3, 5)
    assert len(parts) == 3


def test_fetch_one_request_per_chunk(no_sleep: list[float]) -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json={"meta": {}, "aggregatedData": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    entsog.fetch("DE", date(2026, 1, 1), date(2026, 2, 10), client=client, sleep=no_sleep.append)
    assert [u.params["from"] for u in seen] == ["2026-01-01", "2026-02-01"]
    assert seen[0].params["indicator"] == "Physical Flow"
    assert no_sleep == [entsog.MIN_SECONDS_BETWEEN_CALLS]


def test_fetch_treats_404_as_no_data(no_sleep: list[float]) -> None:
    client = client_for({"message": "No Data Available"}, status=404)
    assert entsog.fetch("DE", START, END, client=client, sleep=no_sleep.append) == []


def test_unknown_unit_blocks_write() -> None:
    bad = load_fixture("entsog_de.json")
    for r in bad["aggregatedData"]:
        r["unit"] = "m3/h"
    sink = Sink()
    with pytest.raises(QualityError, match=r"\[unit\]"):
        cli.ingest_flows(
            ["DE"], START, END, client=client_for(bad), write=sink, today=TODAY, sleep=print
        )
    assert sink.rows == []


def test_implausible_flow_blocks_write() -> None:
    bad = load_fixture("entsog_de.json")
    bad["aggregatedData"][0]["value"] = 9.48e12  # 9,480 TWh: a unit mix-up
    with pytest.raises(QualityError, match="range:physical_flow_twh"):
        cli.ingest_flows(
            ["DE"], START, END, client=client_for(bad), write=Sink(), today=TODAY, sleep=print
        )


def test_ingest_flows_writes_rows() -> None:
    sink = Sink()
    n = cli.ingest_flows(
        ["DE"],
        START,
        END,
        client=client_for(load_fixture("entsog_de.json")),
        write=sink,
        today=TODAY,
        sleep=print,
    )
    assert n == 15
    assert all(isinstance(r, entsog.FlowDay) for r in sink.rows)


def test_check_warns_on_gaps() -> None:
    rows, units = entsog.parse(raw(), "DE", START, END, now=NOW)
    rows = [r for r in rows if r.gas_day != date(2026, 12, 15)]
    issues = entsog.check(rows, units, START, END, date(2026, 12, 30))
    assert [(i.check, i.severity) for i in issues] == [("no_gaps", "warning")]


def test_fetch_does_not_duplicate_chunk_boundary_days(no_sleep: list[float]) -> None:
    """Each request asks one day past its chunk; that day must only come from the next chunk."""
    template = raw()[0]

    def handler(request: httpx.Request) -> httpx.Response:
        first = date.fromisoformat(request.url.params["from"])
        last = date.fromisoformat(request.url.params["to"])  # served inclusive, worst case
        days = [date.fromordinal(n) for n in range(first.toordinal(), last.toordinal() + 1)]
        body = [{**template, "periodFrom": f"{d.isoformat()}T06:00:00+01:00"} for d in days]
        return httpx.Response(200, json={"meta": {}, "aggregatedData": body})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    start, end = date(2021, 9, 12), date(2021, 11, 12)  # chunk boundaries 2021-10-13, 11-12
    records = entsog.fetch("DE", start, end, client=client, sleep=no_sleep.append)
    rows, units = entsog.parse(records, "DE", start, end, now=NOW)
    assert len(rows) == (end - start).days + 1
    issues = entsog.check(rows, units, start, end, TODAY)
    assert not [i for i in issues if i.check == "unique_key"]


def _many_rows(n: int) -> list[entsog.FlowDay]:
    rows, _ = entsog.parse(raw(), "DE", START, END, now=NOW)
    return [rows[0].model_copy(update={"adjacent_system_key": f"X{i}"}) for i in range(n)]


def test_isolated_outlier_is_quarantined_not_blocking() -> None:
    rows = _many_rows(200)
    rows[7] = rows[7].model_copy(update={"physical_flow_twh": 24.9408847})
    clean, issues = entsog.quarantine_outliers(rows)
    assert clean[7].physical_flow_twh is None
    assert clean[8].physical_flow_twh == rows[8].physical_flow_twh
    assert [(i.check, i.severity) for i in issues] == [("quarantine:physical_flow_twh", "warning")]
    assert "24.9408847" in issues[0].message
    assert not [i for i in entsog.check(clean, {"kWh/d"}, START, END, TODAY) if "range" in i.check]


def test_many_outliers_are_not_quarantined() -> None:
    rows = [r.model_copy(update={"physical_flow_twh": 948.0}) for r in _many_rows(200)[:10]]
    rows += _many_rows(200)[10:]
    clean, issues = entsog.quarantine_outliers(rows)
    assert clean == rows
    assert issues == []
