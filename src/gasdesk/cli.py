"""Command line: `gasdesk ask "question"` (the cited research agent), `gasdesk why` (why did
prices move), `gasdesk db init`, `gasdesk ingest {storage,lng,weather,flows,prices,reports}`,
`gasdesk quality` (cross-source audit of what is stored) and `gasdesk mcp {serve,tools,call}`
(the agent's MCP data tools)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from typing import Any

import anyio
import httpx
import pandas as pd
import psycopg
from pydantic import BaseModel, ValidationError
from pypdf.errors import PdfReadError

from gasdesk.agent import toolbox, workflows
from gasdesk.agent.gemini import GeminiError, GeminiModel
from gasdesk.agent.loop import Model
from gasdesk.config import Settings
from gasdesk.ingest import audit, entsog, gie, openmeteo, prices, reports
from gasdesk.ingest.common import utc_now
from gasdesk.ingest.quality import QualityError, QualityIssue, errors
from gasdesk.mcp_server import server as mcp_server
from gasdesk.store import postgres
from gasdesk.store import reports as report_store
from gasdesk.store.arctic import TimeSeriesStore
from gasdesk.store.embeddings import Embedder, make_embedder

log = logging.getLogger("gasdesk")

Writer = Callable[[Sequence[BaseModel]], int]
FrameWriter = Callable[[str, pd.DataFrame], int]  # (symbol, frame) -> rows written

DEFAULT_COUNTRIES = {
    "storage": ["EU", "DE", "NL", "FR", "IT", "AT", "GB"],
    "lng": ["EU", "DE", "NL", "FR", "IT", "BE", "ES", "GB"],
    "weather": sorted(openmeteo.COUNTRY_CITIES),
    "flows": ["DE", "NL", "FR", "IT", "AT", "BE"],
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


def ingest_flows(
    countries: Sequence[str],
    start: date,
    end: date,
    *,
    client: httpx.Client,
    write: Writer,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Fetch, check and store ENTSOG daily physical flows. Returns rows written."""
    today = today or utc_now().date()
    total = 0
    for country in countries:
        raw = entsog.fetch(country, start, end, client=client, sleep=sleep)
        rows, units = entsog.parse(raw, country, start, end)
        rows, quarantined = entsog.quarantine_outliers(rows)
        _gate(quarantined + entsog.check(rows, units, start, end, today), f"flows {country}")
        total += write(rows)
        log.info("flows %s: wrote %d rows", country, len(rows))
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


def _price_series(value: str) -> list[prices.Series]:
    names = [v.strip().lower() for v in value.split(",") if v.strip()]
    bad = [n for n in names if n not in prices.ALL_SERIES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown series {bad}; pick from {prices.ALL_SERIES}")
    return [n for n in prices.ALL_SERIES if n in names]


def price_keys_missing(series: Sequence[prices.Series], settings: Settings) -> list[str]:
    """Env vars that the requested price series need but are not set."""
    missing = []
    if settings.fred_api_key is None and {"fx", "henry_hub", "imf"} & set(series):
        missing.append("GASDESK_FRED_API_KEY")
    if settings.eia_api_key is None and "henry_hub" in series:
        missing.append("GASDESK_EIA_API_KEY")
    return missing


def ingest_prices(
    series: Sequence[prices.Series],
    start: date,
    end: date,
    *,
    eia_key: str | None,
    fred_key: str | None,
    client: httpx.Client,
    write: FrameWriter,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Fetch, check and store price series in ArcticDB. Returns rows written."""
    today = today or utc_now().date()
    now = utc_now()
    total = 0

    def store(symbol: str, df: pd.DataFrame, issues: list[QualityIssue]) -> None:
        nonlocal total
        _gate(issues, f"prices {symbol}")
        n = write(symbol, df)
        total += n
        log.info("prices %s: wrote %d rows", symbol, n)

    def need_fred() -> str:
        if fred_key is None:
            raise ValueError("GASDESK_FRED_API_KEY is not set")
        return fred_key

    fx: list[prices.Observation] = []
    fx_url = ""
    if {"fx", "henry_hub"} & set(series):
        # Look back a few days so the first prices can borrow the last FX rate before start.
        lookback = start - timedelta(days=prices.FX_FILL_DAYS + 5)
        raw, fx_url = prices.fetch_fred(
            prices.FRED_FX_DAILY, lookback, end, api_key=need_fred(), client=client, sleep=sleep
        )
        fx = prices.parse_fred(raw)
        if "fx" in series:
            in_window = [o for o in fx if start <= o.day <= end]
            df = prices.fx_frame(in_window, fx_url, now)
            store(
                "fx_usd_per_eur",
                df,
                prices.check_prices("fx_usd_per_eur", df, start, end, today),
            )

    if "ttf" in series:
        result, url = prices.fetch_yahoo(
            prices.YAHOO_TTF_TICKER, start, end, client=client, sleep=sleep
        )
        obs, currency = prices.parse_yahoo(result, today)
        obs = [o for o in obs if start <= o.day <= end]
        df = prices.ttf_frame(obs, url, now)
        issues = prices.check_currency(currency, "EUR", "ttf_front_month")
        issues += prices.check_prices("ttf_front_month", df, start, end, today)
        store("ttf_front_month", df, issues)

    if "henry_hub" in series:
        if eia_key is None:
            raise ValueError("GASDESK_EIA_API_KEY is not set")
        rows, url = prices.fetch_eia(
            prices.EIA_HENRY_HUB_SERIES, start, end, api_key=eia_key, client=client, sleep=sleep
        )
        obs, units = prices.parse_eia(rows)
        df = prices.henry_hub_frame(obs, fx, url, fx_url, now)
        issues = prices.check_eia_units(units, "henry_hub_spot")
        issues += prices.check_prices("henry_hub_spot", df, start, end, today)
        store("henry_hub_spot", df, issues)

    if "imf" in series:
        month_start = start.replace(day=1)
        raw, url = prices.fetch_fred(
            prices.FRED_EU_GAS_MONTHLY,
            month_start,
            end,
            api_key=need_fred(),
            client=client,
            sleep=sleep,
        )
        raw_fx, m_fx_url = prices.fetch_fred(
            prices.FRED_FX_MONTHLY,
            month_start,
            end,
            api_key=need_fred(),
            client=client,
            sleep=sleep,
        )
        df = prices.imf_frame(prices.parse_fred(raw), prices.parse_fred(raw_fx), url, m_fx_url, now)
        issues = prices.check_prices(
            "eu_gas_imf_monthly", df, month_start, end, today, monthly=True
        )
        store("eu_gas_imf_monthly", df, issues)
    return total


StoredVersion = Callable[[str], tuple[str, str] | None]  # url -> (sha256, model) or None
DocumentWriter = Callable[[reports.ReportDocument, Sequence[reports.ReportChunk]], int]


def ingest_report(
    source: reports.ReportSource,
    *,
    client: httpx.Client,
    embedder: Embedder,
    stored: StoredVersion,
    write: DocumentWriter,
    today: date | None = None,
    force: bool = False,
) -> int | None:
    """Fetch, extract, chunk, embed, check and store one report. Returns passages written, or
    None if the stored copy already has the same text and embedding model."""
    today = today or utc_now().date()
    url = str(source.url)
    content, content_type = reports.fetch(url, client)
    extracted = reports.extract(content, content_type)
    for note in extracted.notes:
        log.warning("%s: %s", url, note)
    title, published = reports.resolve_metadata(source, extracted)
    if published is None:
        raise QualityError(
            [
                QualityIssue(
                    "published_on",
                    "error",
                    f"{url}: no publication date in the page, PDF or URL; add published_on to "
                    "report_sources.json (or pass --published)",
                )
            ]
        )
    text = extracted.text
    digest = reports.sha256(text)
    if not force and stored(url) == (digest, embedder.name):
        log.info("%s: unchanged, skipped", url)
        return None
    pieces = reports.chunk_pages(extracted.pages, content_type)
    vectors = embedder.embed_passages([p for _, p in pieces]) if pieces else []
    document = reports.ReportDocument(
        source_url=url,
        source=source.publisher,
        title=title,
        published_on=published,
        content_type=content_type,
        content_sha256=digest,
        text_chars=len(text),
        pages=len(extracted.pages),
        embedding_model=embedder.name,
        ingested_at_utc=utc_now(),
    )
    chunks = [
        reports.ReportChunk(source_url=url, chunk_no=n, page=page, text=passage, embedding=vector)
        for n, ((page, passage), vector) in enumerate(zip(pieces, vectors, strict=True))
    ]
    _gate(reports.check(document, chunks, today), f"report {url}")
    written = write(document, chunks)
    log.info("%s (%s, %s): %d passages", title, source.publisher, published, written)
    return written


def ingest_reports(
    sources: Sequence[reports.ReportSource],
    *,
    client: httpx.Client,
    embedder: Embedder,
    stored: StoredVersion,
    write: DocumentWriter,
    today: date | None = None,
    force: bool = False,
) -> tuple[int, int, list[str]]:
    """Ingest each report; one failure does not stop the rest. Returns (passages written,
    documents skipped as unchanged, failure messages)."""
    written, skipped, failed = 0, 0, []
    for source in sources:
        try:
            n = ingest_report(
                source,
                client=client,
                embedder=embedder,
                stored=stored,
                write=write,
                today=today,
                force=force,
            )
        except (httpx.HTTPError, QualityError, PdfReadError, ValueError) as exc:
            message = f"{source.url}: {type(exc).__name__}: {exc}"
            log.error("%s", message)
            failed.append(message)
            continue
        if n is None:
            skipped += 1
        else:
            written += n
    return written, skipped, failed


def _json_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError('expected a JSON object, e.g. \'{"country": "EU"}\'')
    return parsed


def _countries(value: str) -> list[str]:
    return [c.strip().upper() for c in value.split(",") if c.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gasdesk", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask the research agent a question (needs a Gemini key)")
    ask.add_argument("question", help='e.g. "How full is EU gas storage against the 5-year range?"')
    ask.add_argument(
        "--show-work", action="store_true", help="print the plan and each tool call as it runs"
    )

    why = sub.add_parser(
        "why", help="why did prices move: the move, the fundamentals and the news, cited"
    )
    why.add_argument("--series", choices=list(workflows.SERIES_LABELS), default="ttf")
    why.add_argument(
        "--start", type=date.fromisoformat, help="first day, YYYY-MM-DD (default: 7 days ago)"
    )
    why.add_argument("--end", type=date.fromisoformat, help="last day, YYYY-MM-DD (default: today)")
    why.add_argument(
        "--show-work", action="store_true", help="print the plan and each tool call as it runs"
    )

    db = sub.add_parser("db", help="database admin")
    db.add_argument("action", choices=["init"], help="create tables (idempotent)")

    quality = sub.add_parser("quality", help="audit stored data: staleness, gaps, units, sources")
    quality.add_argument(
        "--days", type=int, default=90, help="look for gaps over the last N days (default 90)"
    )
    quality.add_argument(
        "--no-postgres", action="store_true", help="audit only ArcticDB (Postgres not running)"
    )

    mcp = sub.add_parser("mcp", help="the agent's data tools over MCP")
    mcp.add_argument(
        "action",
        choices=["serve", "tools", "call"],
        help="serve: run the MCP server on stdio; tools: list them; call: run one and print JSON",
    )
    mcp.add_argument("tool", nargs="?", help="call only: tool name, e.g. get_storage")
    mcp.add_argument(
        "--args",
        type=_json_object,
        default={},
        help='call only: JSON arguments, e.g. \'{"country": "EU", "start": "2026-12-01"}\'',
    )

    ingest = sub.add_parser(
        "ingest", help="fetch, check and store a source (prices: ArcticDB, others: Postgres)"
    )
    ingest.add_argument(
        "source", choices=["storage", "lng", "weather", "flows", "prices", "reports"]
    )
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
        "--series",
        type=_price_series,
        help=f"prices only: comma-separated, any of {','.join(prices.ALL_SERIES)} (default: all)",
    )
    ingest.add_argument(
        "--url",
        help="reports only: load this HTML page or PDF instead of the catalogue "
        "(report_sources.json); needs --publisher",
    )
    ingest.add_argument("--publisher", help="reports only: with --url, e.g. ACER, GIE, ENTSOG")
    ingest.add_argument("--title", help="reports only: with --url, if the page has no title")
    ingest.add_argument(
        "--published",
        type=date.fromisoformat,
        help="reports only: with --url, publication date YYYY-MM-DD if the page has none",
    )
    ingest.add_argument(
        "--force", action="store_true", help="reports only: re-embed even if the text is unchanged"
    )
    ingest.add_argument(
        "--dry-run", action="store_true", help="fetch and run quality checks, but do not write"
    )
    return parser


def use_utf8_output() -> None:
    """Write stdout and stderr as UTF-8. On Windows they default to the ANSI code page (cp1252),
    so dashes, degree signs and other non-ASCII text in answers print as junk in the console."""
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None) or ""
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None and encoding.replace("-", "").lower() != "utf8":
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_output()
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

    if args.command == "quality":
        return _main_quality(args, settings)

    if args.command == "ask":
        return _main_ask(args, settings)

    if args.command == "why":
        return _main_why(args, settings)

    if args.command == "mcp":
        return _main_mcp(args, settings)

    if args.source == "reports":
        return _main_reports(args, settings)

    end: date = args.end or utc_now().date()
    countries: list[str] = args.countries or DEFAULT_COUNTRIES.get(args.source, [])
    if args.source != "weather" or args.kind == "observed":
        if args.start is None:
            log.error("--start is required")
            return 2
        if args.start > end:
            log.error("--start is after --end")
            return 2

    if args.source == "prices":
        return _main_prices(args, settings, end)

    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        conn = None if args.dry_run else postgres.connect(settings.database_url)
        try:

            def write(rows: Sequence[BaseModel]) -> int:
                return len(rows) if conn is None else postgres.upsert(conn, rows)

            if args.source == "flows":
                n = ingest_flows(countries, args.start, end, client=client, write=write)
            elif args.source == "weather":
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


def _main_quality(args: argparse.Namespace, settings: Settings) -> int:
    today = utc_now().date()
    start = today - timedelta(days=args.days)
    parts = [audit.load_arctic(TimeSeriesStore(settings.arctic_uri), start)]
    if not args.no_postgres:
        try:
            with postgres.connect(settings.database_url) as conn:
                parts.append(audit.load_postgres(conn, start))
        except psycopg.OperationalError as exc:
            log.error("cannot reach Postgres (%s); start it or pass --no-postgres", exc)
            return 2
    statuses, issues = audit.run_audit(audit.merge(*parts), start, today)
    print(audit.format_report(statuses, issues))
    return 1 if errors(issues) else 0


def gemini_model(settings: Settings) -> Model:
    """The agent's model. Tests replace this to run `gasdesk ask` without the Gemini API."""
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
        raise ValueError("GASDESK_GEMINI_API_KEY is not set (put it in .env)")
    return GeminiModel(settings.gemini_api_key.get_secret_value(), settings.gemini_model)


def _main_ask(args: argparse.Namespace, settings: Settings) -> int:
    return _run_agent(args.question, args.show_work, settings)


def _main_why(args: argparse.Namespace, settings: Settings) -> int:
    end: date = args.end or utc_now().date()
    start: date = args.start or end - timedelta(days=7)
    if start >= end:
        log.error("--start must be before --end")
        return 2
    question = workflows.price_move_question(args.series, start, end)
    print(f"Q: {question}\n")
    return _run_agent(question, args.show_work, settings)


def _run_agent(question: str, show_work: bool, settings: Settings) -> int:
    try:
        model = gemini_model(settings)
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    backends = mcp_server.Backends.from_settings(settings)
    on_step = (lambda step: print(f"  .. {step}", file=sys.stderr)) if show_work else None
    try:
        answer = anyio.run(toolbox.ask, question, model, backends, on_step)
    except GeminiError as exc:
        log.error("%s", exc)
        return 1
    print(answer.markdown())
    if answer.refused:
        for issue in answer.issues:
            log.warning("citation check: %s", issue)
        return 1
    return 0


def _main_reports(args: argparse.Namespace, settings: Settings) -> int:
    if args.url:
        if not args.publisher:
            log.error("--url needs --publisher, e.g. --publisher ACER")
            return 2
        try:
            sources = [
                reports.ReportSource(
                    url=args.url,
                    publisher=args.publisher,
                    title=args.title,
                    published_on=args.published,
                )
            ]
        except ValidationError as exc:
            log.error("bad --url: %s", exc.errors()[0]["msg"])
            return 2
    else:
        sources = reports.load_catalogue()
    embedder = make_embedder(
        settings.embedding_model,
        settings.embedding_cache,
        settings.report_min_similarity,
    )
    conn = None if args.dry_run else postgres.connect(settings.database_url)
    try:

        def stored(url: str) -> tuple[str, str] | None:
            return None if conn is None else report_store.stored_version(conn, url)

        def write(document: reports.ReportDocument, chunks: Sequence[reports.ReportChunk]) -> int:
            return (
                len(chunks)
                if conn is None
                else report_store.replace_document(conn, document, chunks)
            )

        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=True) as client:
            written, skipped, failed = ingest_reports(
                sources,
                client=client,
                embedder=embedder,
                stored=stored,
                write=write,
                force=args.force,
            )
    finally:
        if conn is not None:
            conn.close()
    log.info(
        "reports: %d passages %s, %d unchanged, %d failed (of %d documents)",
        written,
        "checked" if args.dry_run else "written",
        skipped,
        len(failed),
        len(sources),
    )
    return 1 if failed else 0


def _main_mcp(args: argparse.Namespace, settings: Settings) -> int:
    if args.action == "serve":
        mcp_server.serve(settings)
        return 0
    backends = mcp_server.Backends.from_settings(settings)
    if args.action == "tools":
        for name, description in anyio.run(mcp_server.list_tools, backends):
            print(f"{name:26} {description}")
        return 0
    if not args.tool:
        log.error("name the tool to call, e.g. gasdesk mcp call get_storage --args '{...}'")
        return 2
    ok, text = anyio.run(mcp_server.call_tool, backends, args.tool, args.args)
    print(text if ok else f"error: {text}", file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def _main_prices(args: argparse.Namespace, settings: Settings, end: date) -> int:
    series: list[prices.Series] = args.series or list(prices.ALL_SERIES)
    missing = price_keys_missing(series, settings)
    if missing:
        log.error("%s not set (put it in .env), or pick --series ttf", ", ".join(missing))
        return 2
    store = None if args.dry_run else TimeSeriesStore(settings.arctic_uri)

    def write(symbol: str, df: pd.DataFrame) -> int:
        return len(df) if store is None else store.upsert(prices.LIBRARY, symbol, df)

    eia = settings.eia_api_key.get_secret_value() if settings.eia_api_key else None
    fred = settings.fred_api_key.get_secret_value() if settings.fred_api_key else None
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
            n = ingest_prices(
                series, args.start, end, eia_key=eia, fred_key=fred, client=client, write=write
            )
    except QualityError as exc:
        log.error("%s", exc)
        return 1
    log.info("prices: %d rows %s", n, "checked" if args.dry_run else "written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
