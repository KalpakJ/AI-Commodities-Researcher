import io
import sys
from collections.abc import Sequence
from datetime import date

import httpx
import pytest
from pydantic import BaseModel

from gasdesk import cli
from gasdesk.config import Settings
from gasdesk.ingest import gie
from gasdesk.ingest.quality import QualityError
from tests.conftest import load_fixture

START, END = date(2026, 12, 14), date(2026, 12, 16)
TODAY = date(2026, 12, 18)


class Sink:
    def __init__(self) -> None:
        self.rows: list[BaseModel] = []

    def __call__(self, rows: Sequence[BaseModel]) -> int:
        self.rows.extend(rows)
        return len(rows)


def agsi_client(body_page1: dict[str, object] | None = None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params["page"]
        if page == "1" and body_page1 is not None:
            return httpx.Response(200, json=body_page1)
        return httpx.Response(200, json=load_fixture(f"agsi_de_page{page}.json"))

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gie, "MIN_SECONDS_BETWEEN_CALLS", 0.0)


def test_ingest_storage_writes_checked_rows() -> None:
    sink = Sink()
    n = cli.ingest_gie(
        "agsi", ["DE"], START, END, api_key="k", client=agsi_client(), write=sink, today=TODAY
    )
    assert n == 3
    assert all(isinstance(r, gie.StorageDay) for r in sink.rows)


def test_quality_error_blocks_write() -> None:
    bad = load_fixture("agsi_de_page1.json")
    bad["data"][0]["full"] = "250.0"
    sink = Sink()
    with pytest.raises(QualityError, match="range:full_pct"):
        cli.ingest_gie(
            "agsi",
            ["DE"],
            START,
            END,
            api_key="k",
            client=agsi_client(bad),
            write=sink,
            today=TODAY,
        )
    assert sink.rows == []


def test_ingest_weather_observed_needs_dates() -> None:
    with pytest.raises(ValueError, match="--start"):
        cli.ingest_weather(["NL"], "observed", None, None, client=httpx.Client(), write=Sink())


def test_parser_reads_countries_and_dates() -> None:
    args = cli.build_parser().parse_args(
        ["ingest", "storage", "--start", "2020-01-01", "--countries", "eu, de", "--dry-run"]
    )
    assert args.start == date(2020, 1, 1)
    assert args.countries == ["EU", "DE"]
    assert args.dry_run


def test_storage_without_key_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GASDESK_GIE_API_KEY", raising=False)
    monkeypatch.setattr(cli, "Settings", lambda: Settings(_env_file=None))
    assert cli.main(["ingest", "storage", "--start", "2026-12-01", "--dry-run"]) == 2


def test_start_after_end_exits_2() -> None:
    assert cli.main(["ingest", "lng", "--start", "2026-12-10", "--end", "2026-12-01"]) == 2


def test_output_is_utf8_on_a_cp1252_console(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252")  # the Windows default
    monkeypatch.setattr(sys, "stdout", console)
    cli.use_utf8_output()
    text = "Storage 82% \u2014 5-yr range 70\u201390%, HDD 14\u00b0C"
    print(text)
    console.flush()
    assert raw.getvalue().decode("utf-8") == text + "\n"
