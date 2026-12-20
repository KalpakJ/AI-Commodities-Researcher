"""Dagster definitions: one asset per source, a quality audit after them, and a daily schedule.

Run the UI and scheduler with `uv run dagster dev -m gasdesk.pipeline.definitions` (see README).

- Retries: each ingest retries up to 3 times with exponential backoff (1, 2, 4 min, jittered) on
  network or server errors. A failed quality check, a frame that breaks the store schema, or a
  missing API key fails at once, because retrying cannot fix it.
- Run log: Dagster keeps every run, its logs and each asset's metadata (rows written, window,
  notes) in DAGSTER_HOME. The quality audit attaches its full report to every run.
"""

# No `from __future__ import annotations`: Dagster inspects the `context` annotation at runtime.

from collections.abc import Callable
from datetime import date
from typing import Final

import dagster as dg

from gasdesk.config import Settings
from gasdesk.ingest.common import utc_now
from gasdesk.ingest.quality import QualityError, errors
from gasdesk.pipeline import tasks
from gasdesk.store.arctic import SchemaError

GROUP: Final = "gasdesk"
SCHEDULE_CRON: Final = "0 20 * * *"  # GIE publishes at 18:00 CET and revises at 19:30
SCHEDULE_TIMEZONE: Final = "Europe/Brussels"

RETRY_POLICY: Final = dg.RetryPolicy(
    max_retries=3, delay=60, backoff=dg.Backoff.EXPONENTIAL, jitter=dg.Jitter.PLUS_MINUS
)


def _run_step(
    context: dg.AssetExecutionContext, step: Callable[[Settings, date], tasks.StepResult]
) -> dg.MaterializeResult[None]:
    """Run one ingest step and turn its result, or its failure, into Dagster terms."""
    try:
        result = step(Settings(), utc_now().date())
    except (QualityError, SchemaError, tasks.MissingConfig) as exc:
        raise dg.Failure(description=str(exc), allow_retries=False) from exc
    for note in result.notes:
        context.log.info(note)
    metadata: dict[str, dg.RawMetadataValue] = {"rows_written": result.rows}
    if result.start is not None and result.end is not None:
        metadata["window"] = f"{result.start.isoformat()} to {result.end.isoformat()}"
    if result.notes:
        metadata["notes"] = "; ".join(result.notes)
    return dg.MaterializeResult(metadata=metadata)


@dg.asset(group_name=GROUP, retry_policy=RETRY_POLICY, kinds={"postgres"})
def storage(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """GIE AGSI+ daily storage -> storage_daily."""
    return _run_step(context, lambda s, d: tasks.run_gie("agsi", s, d))


@dg.asset(group_name=GROUP, retry_policy=RETRY_POLICY, kinds={"postgres"})
def lng(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """GIE ALSI daily LNG send-out and inventory -> lng_daily."""
    return _run_step(context, lambda s, d: tasks.run_gie("alsi", s, d))


@dg.asset(group_name=GROUP, retry_policy=RETRY_POLICY, kinds={"postgres"})
def weather(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """Open-Meteo observed temperatures and HDD, plus the latest forecast -> weather_daily."""
    return _run_step(context, tasks.run_weather)


@dg.asset(group_name=GROUP, retry_policy=RETRY_POLICY, kinds={"postgres"})
def flows(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """ENTSOG daily physical flows -> flows_daily."""
    return _run_step(context, tasks.run_flows)


@dg.asset(group_name=GROUP, retry_policy=RETRY_POLICY, kinds={"arcticdb"})
def prices(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """TTF, Henry Hub, USD/EUR and the IMF monthly price -> ArcticDB library `prices`."""
    return _run_step(context, tasks.run_prices)


INGEST_ASSETS: Final = [storage, lng, weather, flows, prices]


@dg.asset(group_name=GROUP, deps=INGEST_ASSETS)
def quality_audit(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """`gasdesk quality` across both stores. Fails the run on any error-severity issue."""
    report, issues = tasks.run_audit(Settings(), utc_now().date())
    context.log.info("\n%s", report)
    failed = errors(issues)
    metadata: dict[str, dg.RawMetadataValue] = {
        "errors": len(failed),
        "warnings": len(issues) - len(failed),
        "report": dg.MetadataValue.md(f"```\n{report}\n```"),
    }
    if failed:
        raise dg.Failure(
            description=f"{len(failed)} data-quality error(s)",
            metadata=metadata,
            allow_retries=False,
        )
    return dg.MaterializeResult(metadata=metadata)


daily_job: Final = dg.define_asset_job(
    "daily_ingest",
    selection=dg.AssetSelection.groups(GROUP),
    description="Fetch the trailing window of every source, then audit both stores.",
)

daily_schedule: Final = dg.ScheduleDefinition(
    name="daily_ingest_schedule",
    job=daily_job,
    cron_schedule=SCHEDULE_CRON,
    execution_timezone=SCHEDULE_TIMEZONE,
    default_status=dg.DefaultScheduleStatus.RUNNING,
)

defs: Final = dg.Definitions(
    assets=[*INGEST_ASSETS, quality_audit],
    jobs=[daily_job],
    schedules=[daily_schedule],
)
