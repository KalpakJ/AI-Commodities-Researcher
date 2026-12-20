from collections.abc import Sequence
from datetime import date
from typing import Any

import dagster as dg
import pandas as pd
import pytest
from pydantic import SecretStr

from gasdesk import cli
from gasdesk.config import Settings
from gasdesk.ingest import prices
from gasdesk.ingest.quality import QualityError, QualityIssue
from gasdesk.pipeline import definitions as d
from gasdesk.pipeline import tasks
from gasdesk.store.arctic import SchemaError

TODAY = date(2026, 12, 20)


def no_keys() -> Settings:
    return Settings(
        _env_file=None,
        gie_api_key=None,
        eia_api_key=None,
        fred_api_key=None,
    )


def test_definitions_load_with_a_daily_schedule() -> None:
    defs = d.defs
    job = defs.resolve_job_def("daily_ingest")
    assert {k.to_user_string() for k in job.asset_layer.executable_asset_keys} == {
        "storage",
        "lng",
        "weather",
        "flows",
        "prices",
        "quality_audit",
    }
    schedule = defs.resolve_schedule_def("daily_ingest_schedule")
    assert schedule.cron_schedule == "0 20 * * *"
    assert schedule.execution_timezone == "Europe/Brussels"
    assert schedule.default_status == dg.DefaultScheduleStatus.RUNNING


def test_every_ingest_retries_and_the_audit_runs_after_them() -> None:
    for asset in d.INGEST_ASSETS:
        policy = asset.op.retry_policy
        assert policy is not None
        assert policy.max_retries == 3
        assert policy.backoff == dg.Backoff.EXPONENTIAL
    upstream = d.quality_audit.asset_deps[dg.AssetKey("quality_audit")]
    assert upstream == {a.key for a in d.INGEST_ASSETS}


def test_ingest_asset_logs_rows_and_window(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(dataset: str, settings: Settings, today: date) -> tasks.StepResult:
        assert dataset == "agsi"
        return tasks.StepResult(70, date(2026, 12, 10), date(2026, 12, 20))

    monkeypatch.setattr(tasks, "run_gie", fake)
    result = dg.materialize([d.storage])
    assert result.success
    meta = result.asset_materializations_for_node("storage")[0].metadata
    assert meta["rows_written"].value == 70
    assert meta["window"].value == "2026-12-10 to 2026-12-20"


@pytest.mark.parametrize(
    "exc",
    [
        QualityError([QualityIssue("range:full_pct", "error", "DE 2026-12-19=250")]),
        tasks.MissingConfig("GASDESK_GIE_API_KEY is not set"),
        SchemaError("index must be tz-aware UTC, got tz=None"),
    ],
)
def test_quality_schema_and_config_errors_are_not_retried(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    calls: list[str] = []

    def fake(dataset: str, settings: Settings, today: date) -> tasks.StepResult:
        calls.append(dataset)
        raise exc

    monkeypatch.setattr(tasks, "run_gie", fake)
    result = dg.materialize([d.lng], raise_on_error=False)
    assert not result.success
    assert calls == ["alsi"]


def test_audit_fails_the_run_on_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    issues = [
        QualityIssue("stale", "error", "storage_daily EU: 9 days old"),
        QualityIssue("no_gaps", "warning", "1 missing day"),
    ]
    monkeypatch.setattr(tasks, "run_audit", lambda s, t: ("report", issues))
    result = dg.materialize([d.quality_audit], raise_on_error=False)
    assert not result.success


def test_audit_passes_with_only_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    issues = [QualityIssue("no_gaps", "warning", "1 missing day")]
    monkeypatch.setattr(tasks, "run_audit", lambda s, t: ("report", issues))
    result = dg.materialize([d.quality_audit])
    meta = result.asset_materializations_for_node("quality_audit")[0].metadata
    assert meta["errors"].value == 0
    assert meta["warnings"].value == 1


def test_window_ends_today() -> None:
    assert tasks.window("storage", TODAY) == (date(2026, 12, 10), TODAY)
    assert tasks.window("weather", TODAY) == (date(2026, 12, 6), TODAY)


def test_gie_step_needs_a_key() -> None:
    with pytest.raises(tasks.MissingConfig, match="GASDESK_GIE_API_KEY"):
        tasks.run_gie("agsi", no_keys(), TODAY)


def test_prices_step_skips_series_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[prices.Series], date, date]] = []

    def fake_ingest(series: Sequence[prices.Series], start: date, end: date, **kw: Any) -> int:
        calls.append((list(series), start, end))
        return 10

    class FakeStore:
        def __init__(self, uri: str) -> None: ...

        def upsert(self, library: str, symbol: str, df: pd.DataFrame) -> int:
            return len(df)

    monkeypatch.setattr(cli, "ingest_prices", fake_ingest)
    monkeypatch.setattr(tasks, "TimeSeriesStore", FakeStore)
    result = tasks.run_prices(no_keys(), TODAY)
    assert calls == [(["ttf"], date(2026, 12, 6), TODAY)]
    assert result.rows == 10
    assert any("henry_hub" in n for n in result.notes)

    with_keys = no_keys().model_copy(
        update={"eia_api_key": SecretStr("e"), "fred_api_key": SecretStr("f")}
    )
    calls.clear()
    result = tasks.run_prices(with_keys, TODAY)
    # Daily series over the short window; the IMF monthly price over ~4 months, since it lags.
    assert calls == [
        (["fx", "ttf", "henry_hub"], date(2026, 12, 6), TODAY),
        (["imf"], date(2026, 8, 22), TODAY),
    ]
    assert result.rows == 20
