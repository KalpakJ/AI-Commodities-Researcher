"""Command line: `gasdesk db init` and `gasdesk ingest {storage,lng,weather}`."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import date

import httpx
from pydantic import BaseModel

from gasdesk.config import Settings
from gasdesk.ingest import gie, openmeteo
from gasdesk.ingest.common import utc_now
from gasdesk.ingest.quality import QualityError, QualityIssue, errors
from gasdesk.store import postgres

log = logging.getLogger("gasdesk")

Writer = Callable[[Sequence[BaseModel]], int]

DEFAULT_COUNTRIES = {
    "storage": ["EU", "DE", "NL", "FR", "IT", "AT", "GB"],
    "lng": ["EU", "DE", "NL", "FR", "IT", "BE", "ES", "GB"],
    "weather": sorted(openmeteo.COUNTRY_CITIES),
}
HTTP_TIMEOUT_SECONDS = 60.0


def _gate(issues: list[QualityIssue], what: str) -> None:
    for issue in issues:
        log.log(
            logging.ERROR if issue.severity == "error" else logging.WARNING,
            "%s [%s] %s",
            what,
            issue.check,
            issue.message,
        )
    if errors(issues):
        raise QualityError(errors(issues))


def ingest_gie(
    dataset: gie.Dataset,
    countries: Sequence[str],
    start: date,
    end: date,
    *,
    api_key: str,
    client: httpx.Client,
    write: Writer,
    today: date | None = None,
) -> int:
    """Fetch, check and store AGSI+ storage or ALSI LNG rows. Returns rows written."""
    today = today or utc_now().date()
    total = 0
    for country in countries:
        raw = gie.fetch(dataset, country, start, end, api_key=api_key, client=client)
        rows: list[gie.StorageDay] | list[gie.LngDay]
        if dataset == "agsi":
            rows = gie.parse_storage(raw, country, start, end)
            issues = gie.check_storage(rows, start, end, today)
        else:
            rows = gie.parse_lng(raw, country, start, end)
            issues = gie.check_lng(rows, start, end, today)
        _gate(issues, f"{dataset} {country}")
        total += write(rows)
        log.info("%s %s: wrote %d rows", dataset, country, len(rows))
    return total


def ingest_weather(
    countries: Sequence[str],
    kind: openmeteo.Kind,
    start: date | None,
    end: date | None,
    *,
    client: httpx.Client,
    write: Writer,
    today: date | None = None,
) -> int:
    """Fetch, check and store Open-Meteo weather. Observed runs year by year."""
    today = today or utc_now().date()
    if kind == "observed":
        if start is None or end is None:
            raise ValueError("observed weather needs --start and --end")
        windows: list[tuple[date | None, date | None]] = list(openmeteo.year_chunks(start, end))
    else:
        windows = [(None, None)]
    total = 0
    for country in countries:
        for w_start, w_end in windows:
            responses, url = openmeteo.fetch(country, kind, w_start, w_end, client=client)
            rows = openmeteo.parse(responses, country, kind, url)
            _gate(openmeteo.check(rows, w_start, w_end, today), f"weather {country}")
            total += write(rows)
            log.info(
                "weather %s %s %s..%s: wrote %d rows", kind, country, w_start, w_end, len(rows)
            )
    return total


def _countries(value: str) -> list[str]:
    return [c.strip().upper() for c in value.split(",") if c.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gasdesk", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    db = sub.add_parser("db", help="database admin")
    db.add_argument("action", choices=["init"], help="create tables (idempotent)")

    ingest = sub.add_parser("ingest", help="fetch a source and store it in Postgres")
    ingest.add_argument("source", choices=["storage", "lng", "weather"])
    ingest.add_argument("--start", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    ingest.add_argument(
        "--end", type=date.fromisoformat, help="last day, YYYY-MM-DD (default: today)"
    )
    ingest.add_argument("--countries", type=_countries, help="comma-separated, e.g. EU,DE,NL")
    ingest.add_argument(
        "--kind",
        choices=["observed", "forecast"],
        default="observed",
        help="weather only: observed archive (needs --start) or the latest forecast",
    )
    ingest.add_argument(
        "--dry-run", action="store_true", help="fetch and run quality checks, but do not write"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request URL at INFO; keep it quiet unless asked.
    logging.getLogger("httpx").setLevel(logging.DEBUG if args.verbose else logging.WARNING)
    settings = Settings()

    if args.command == "db":
        with postgres.connect(settings.database_url) as admin_conn:
            postgres.apply_schema(admin_conn)
        log.info("schema applied")
        return 0

    end: date = args.end or utc_now().date()
    countries: list[str] = args.countries or DEFAULT_COUNTRIES[args.source]
    if args.source != "weather" or args.kind == "observed":
        if args.start is None:
            log.error("--start is required")
            return 2
        if args.start > end:
            log.error("--start is after --end")
            return 2

    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        conn = None if args.dry_run else postgres.connect(settings.database_url)
        try:

            def write(rows: Sequence[BaseModel]) -> int:
                return len(rows) if conn is None else postgres.upsert(conn, rows)

            if args.source == "weather":
                weather_start = args.start if args.kind == "observed" else None
                weather_end = end if args.kind == "observed" else None
                n = ingest_weather(
                    countries, args.kind, weather_start, weather_end, client=client, write=write
                )
            else:
                if settings.gie_api_key is None:
                    log.error("GASDESK_GIE_API_KEY is not set (put it in .env)")
                    return 2
                dataset: gie.Dataset = "agsi" if args.source == "storage" else "alsi"
                n = ingest_gie(
                    dataset,
                    countries,
                    args.start,
                    end,
                    api_key=settings.gie_api_key.get_secret_value(),
                    client=client,
                    write=write,
                )
        except QualityError as exc:
            log.error("%s", exc)
            return 1
        finally:
            if conn is not None:
                conn.close()
    log.info("%s: %d rows %s", args.source, n, "checked" if args.dry_run else "written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
