"""GasDesk MCP server: the data tools in `tools.py`, exposed over the Model Context Protocol.

Run it with `gasdesk mcp serve` (stdio, for an MCP client such as the agent or MCP Inspector),
list the tools with `gasdesk mcp tools`, or call one from the shell with
`gasdesk mcp call get_storage --args '{"country": "EU"}'` (which goes through a real MCP client).

Each tool returns `{data, source}` as structured output. A failure the agent should read, such
as no stored data for the dates asked or a store that is down, comes back as an error result
with a plain message, so the agent can refuse or retry instead of guessing a number.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Final

import psycopg
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import TextContent, ToolAnnotations
from pydantic import AfterValidator, Field

from gasdesk.config import Settings
from gasdesk.ingest.common import utc_now
from gasdesk.mcp_server import tools
from gasdesk.mcp_server.tools import (
    AdjacentKind,
    FlowPoint,
    LngPoint,
    Passage,
    PricePoint,
    PriceSeries,
    StoragePoint,
    StorageVsRange,
    ToolResult,
    WeatherKind,
    WeatherPoint,
)
from gasdesk.store import postgres
from gasdesk.store.arctic import TimeSeriesStore
from gasdesk.store.embeddings import Embedder, make_embedder

INSTRUCTIONS: Final = (
    "Public European natural gas fundamentals: storage, LNG send-out, weather (HDD), pipeline "
    "flows and prices, plus search over GIE, ACER, ENTSOG and ENTSO-E reports and news. Every "
    "result has `data` and `source`. Quote a number only with its "
    "citation (dataset, dates, URL) from `source`. If a tool returns an error, say the data is "
    "not available rather than estimating. Energy is in TWh, prices in EUR/MWh, dates are gas "
    "days (06:00 to 06:00 CET) unless a field says otherwise."
)

Country = Annotated[
    str,
    AfterValidator(tools.country_code),
    Field(description="ISO-2 country code such as DE, NL, FR, IT, GB, or EU for the total."),
]
Start = Annotated[
    date | None,
    Field(description=f"First day, YYYY-MM-DD. Default: {tools.DEFAULT_DAYS} days ago."),
]
End = Annotated[date | None, Field(description="Last day, YYYY-MM-DD. Default: today (UTC).")]

READ_ONLY: Final = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


@dataclass(frozen=True)
class Backends:
    """Where the tools read from. Tests swap these for a temporary schema and store."""

    connect: Callable[[], AbstractContextManager[tools.Conn]]
    store: Callable[[], TimeSeriesStore]
    today: Callable[[], date]
    embedder: Callable[[], Embedder] | None = None  # report search; None: not configured

    @classmethod
    def from_settings(cls, settings: Settings) -> Backends:
        @contextmanager
        def connect() -> Iterator[tools.Conn]:
            with postgres.connect(settings.database_url) as conn:
                yield conn

        store = functools.cache(lambda: TimeSeriesStore(settings.arctic_uri))
        embedder = functools.cache(
            lambda: make_embedder(
                settings.embedding_model,
                settings.embedding_cache,
                settings.report_min_similarity,
            )
        )
        return cls(connect=connect, store=store, today=lambda: utc_now().date(), embedder=embedder)


def _run[T](call: Callable[[], T]) -> T:
    """Turn anticipated failures into ToolError, whose message the agent gets to read."""
    try:
        return call()
    except (tools.NoData, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    except psycopg.OperationalError as exc:
        raise ToolError(f"the Postgres store is unavailable: {exc}") from exc
    except psycopg.errors.UndefinedTable as exc:
        raise ToolError(f"no data loaded yet ({exc}); run `gasdesk db init` and ingest") from exc


def build_server(backends: Backends) -> MCPServer:
    server = MCPServer("gasdesk", instructions=INSTRUCTIONS, log_level="WARNING")

    def with_conn[T](fn: Callable[[tools.Conn], T]) -> T:
        def call() -> T:
            with backends.connect() as conn:
                return fn(conn)

        return _run(call)

    @server.tool(annotations=READ_ONLY)
    def get_storage(
        country: Country, start: Start = None, end: End = None
    ) -> ToolResult[StoragePoint]:
        """Daily gas in storage (TWh), fill (% of working gas volume), injection and withdrawal
        for one country or the EU, from GIE AGSI+."""
        return with_conn(
            lambda c: tools.get_storage(c, country, start, end, today=backends.today())
        )

    @server.tool(annotations=READ_ONLY)
    def get_storage_vs_five_year(
        country: Country,
        gas_day: Annotated[
            date | None, Field(description="Gas day, YYYY-MM-DD. Default: latest stored.")
        ] = None,
    ) -> ToolResult[StorageVsRange]:
        """Storage fill on one gas day against last year and the previous 5 years' min, mean
        and max on the same calendar day (GIE AGSI+). Use it for 'is storage high or low?'."""
        return with_conn(lambda c: tools.get_storage_vs_five_year(c, country, gas_day))

    @server.tool(annotations=READ_ONLY)
    def get_lng(country: Country, start: Start = None, end: End = None) -> ToolResult[LngPoint]:
        """Daily LNG terminal send-out into the grid and LNG tank inventory (TWh) for one
        country or the EU, from GIE ALSI."""
        return with_conn(lambda c: tools.get_lng(c, country, start, end, today=backends.today()))

    @server.tool(annotations=READ_ONLY)
    def get_weather(
        country: Country,
        start: Start = None,
        end: Annotated[
            date | None,
            Field(description="Last day. Default: today, or the forecast horizon for forecasts."),
        ] = None,
        kind: Annotated[
            WeatherKind, Field(description="observed (archive) or forecast (latest run).")
        ] = "observed",
    ) -> ToolResult[WeatherPoint]:
        """Daily population-weighted mean temperature (C) and heating degree days for DE, NL,
        FR, IT or GB, from Open-Meteo. Colder days mean more HDD and more gas demand."""
        return with_conn(
            lambda c: tools.get_weather(c, country, start, end, kind, today=backends.today())
        )

    @server.tool(annotations=READ_ONLY)
    def get_flows(
        country: Country,
        start: Start = None,
        end: End = None,
        adjacent_kind: Annotated[
            AdjacentKind | None,
            Field(description="Only flows to or from this kind of system. Default: all."),
        ] = None,
    ) -> ToolResult[FlowPoint]:
        """Daily physical pipeline entry and exit (TWh) for one country, from ENTSOG, summed by
        what is on the other side: transmission (cross-border), lng, storage, production, ..."""
        return with_conn(
            lambda c: tools.get_flows(c, country, start, end, adjacent_kind, today=backends.today())
        )

    @server.tool(annotations=READ_ONLY)
    def get_prices(
        series: Annotated[
            PriceSeries,
            Field(
                description="ttf: Dutch TTF front-month future (EU benchmark); henry_hub: US "
                "spot; imf: IMF monthly EU gas price."
            ),
        ],
        start: Start = None,
        end: End = None,
    ) -> ToolResult[PricePoint]:
        """Daily gas prices in EUR/MWh (Henry Hub and IMF also in USD/MMBtu). TTF comes from
        Yahoo Finance's continuous front-month series, so it jumps when the contract rolls."""
        return _run(
            lambda: tools.get_prices(backends.store(), series, start, end, today=backends.today())
        )

    @server.tool(annotations=READ_ONLY)
    def search_reports(
        query: Annotated[
            str,
            Field(
                description="What to look for, in plain words, e.g. 'Norwegian outage' or "
                "'LNG imports needed to refill storage'."
            ),
        ],
        published_from: Annotated[
            date | None,
            Field(description="Only reports published on or after this day. Default: all."),
        ] = None,
        published_to: Annotated[
            date | None,
            Field(description="Only reports published on or before this day. Default: today."),
        ] = None,
        publisher: Annotated[
            str | None, Field(description="Only this publisher: GIE, ACER, ENTSOG or ENTSO-E.")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=tools.MAX_PASSAGES)] = 6,
    ) -> ToolResult[Passage]:
        """Search GIE, ACER, ENTSOG and ENTSO-E reports and news for passages on a topic:
        causes of a move, outages, policy, supply outlooks. Each passage has its document,
        publication date and URL; cite them like data. Reports explain; the data tools measure."""
        if backends.embedder is None:
            raise ToolError("report search is not configured on this server")
        embedder = backends.embedder

        return with_conn(
            lambda c: tools.search_reports(
                c,
                embedder(),
                query,
                published_from,
                published_to,
                publisher,
                limit,
                today=backends.today(),
            )
        )

    return server


def serve(settings: Settings) -> None:
    """Run the server over stdio until the client disconnects."""
    build_server(Backends.from_settings(settings)).run("stdio")


async def list_tools(backends: Backends) -> list[tuple[str, str]]:
    """(name, first line of description) for each tool, as an MCP client sees them."""
    async with Client(build_server(backends)) as client:
        listed = await client.list_tools()
    return [(t.name, (t.description or "").split("\n")[0]) for t in listed.tools]


async def call_tool(backends: Backends, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    """Call one tool through an in-process MCP client. Returns (ok, JSON or error text)."""
    async with Client(build_server(backends)) as client:
        result = await client.call_tool(name, arguments)
    if result.is_error or result.structured_content is None:
        text = " ".join(c.text for c in result.content if isinstance(c, TextContent))
        return False, text
    return True, json.dumps(result.structured_content, indent=2)
