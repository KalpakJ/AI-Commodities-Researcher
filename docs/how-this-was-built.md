# How this was built

A running log of what was delegated to Claude Code, what was rewritten by hand, and where the
agent was wrong.

## Day 1 (Sat 20 Dec 2026): repo foundation

**Delegated to Claude Code**
- uv project (Python 3.12, src layout), ruff, mypy (strict), pytest config in `pyproject.toml`
- Package skeleton under `src/gasdesk/` matching the layout in `CLAUDE.md`
- `Settings` class for env-var config, with smoke tests
- GitHub Actions CI: lint, format check, mypy, pytest, and a job that boots Docker Compose and
  checks the pgvector extension is installed
- Docker Compose with Postgres 17 + pgvector

**Rewritten by hand**
- (fill in)

**Where the agent was wrong**
- (fill in)

## Day 2 (Sun 21 Dec 2026): storage, LNG and weather ingestion

**Delegated to Claude Code**
- `ingest/gie.py`: AGSI+ storage and ALSI LNG clients (paging, `x-key` auth, 60 calls/min pacing,
  retries on 429/5xx), Pydantic models for the raw API and for stored rows, GWh to TWh conversion
- `ingest/openmeteo.py`: observed (archive) and forecast temperatures for DE, NL, FR, IT, GB,
  population-weighted over big cities, Eurostat HDD
- `ingest/quality.py`: checks for duplicate keys, gaps, stale data, value ranges, and storage above
  working gas volume; errors block the write
- `store/postgres.py` + `schema.sql`: three tables with idempotent upserts
- `gasdesk` CLI (`db init`, `ingest storage|lng|weather`), 9 golden eval questions, tests

**Decisions**
- Daily fundamentals go to Postgres for now (already in Docker Compose, easy to query from the MCP
  server). ArcticDB can come back later for high-frequency series if needed.
- The test fixtures are hand-written from the GIE API docs, not recorded, because the build
  sandbox could not reach the GIE or Open-Meteo hosts. A real backfill is the first live test.

**Rewritten by hand**
- (fill in)

**Where the agent was wrong**
- (fill in)

## Day 3 (Mon 22 Dec 2026): prices, pipeline flows, ArcticDB, data quality

**Delegated to Claude Code**
- `store/arctic.py`: ArcticDB on a local LMDB folder, with a schema check on every write (UTC
  `date_utc` index, unit suffix on numeric columns, `source` and `source_url` columns)
- `ingest/prices.py`: TTF front month (Yahoo `TTF=F`), Henry Hub spot (EIA RNGWHHD), USD/EUR
  (FRED DEXUSEU) and the IMF monthly EU gas price (FRED PNGASEUUSDM); USD/MMBtu to EUR/MWh
- `ingest/entsog.py`: ENTSOG daily physical flows by country, kWh/d to TWh, gas day from the
  period start, adjacent systems grouped into transmission, LNG, storage and so on
- `ingest/audit.py` + `gasdesk quality`: staleness, gaps, units and cross-source checks over both
  stores (TTF vs IMF, ALSI vs ENTSOG LNG, AGSI+ vs ENTSOG storage)
- 10 more golden questions (prices and flows)

**Decisions**
- Kj chose to keep Postgres for daily fundamentals and add ArcticDB for prices and the analysis
  layer, rather than move everything.
- TTF source: Yahoo `TTF=F`, because no free official daily feed exists. The IMF monthly price is
  stored as an official cross-check.
- All work went into one pull request with one commit per feature, because the session could only
  push one branch.
- Fixtures are again hand-written: the sandbox could not reach EIA, FRED, Yahoo or ENTSOG. The
  ENTSOG field names come from the API manual and the entsog-py client.

**Where the agent was wrong**
- Its first `parse_number` did not treat FRED's `.` as missing; the new FRED fixture caught it.
- Its first unit-suffix list missed `inventory_lng_1000m3`; the audit's Postgres test caught it.

**Rewritten by hand**
- (fill in)

## Day 4 (Tue 23 Dec 2026): daily schedule and storage chart

**Delegated to Claude Code**
- `pipeline/`: Dagster assets for storage, LNG, weather, flows and prices, plus a quality-audit
  asset that runs after them; a daily job at 20:00 Brussels time with retries (exponential
  backoff) and Dagster's run history as the run log. The step logic lives in `tasks.py`, free of
  Dagster, and reuses the CLI's ingest functions.
- `dashboard/`: Streamlit page charting storage fill against the previous 5 years' min, max and
  average, with last year and a cited headline figure
- Tests for the schedule, retry policy, asset graph and seasonal-range maths

**Decisions**
- Each run re-fetches a trailing window (10 to 14 days) rather than only yesterday, so GIE and
  ENTSOG revisions and missed runs are picked up by the next run. Upserts keep this idempotent.
- Quality-check failures and missing API keys are not retried: retrying cannot fix them.
- The 5-year range only shows on days where all 5 reference years have data; 29 Feb is
  interpolated.
- The chart was checked on synthetic data in the sandbox, which cannot reach GIE.

**Where the agent was wrong**
- Its first Dagster module used `from __future__ import annotations`, which turns the `context`
  type hint into a string that Dagster rejects; `dagster definitions validate` caught it.
- The first live run failed on prices: the daily 14-day window holds no IMF monthly observation
  (it lags about two months), and an empty price frame got a tz-naive index that the ArcticDB
  schema check rejects. Dagster then retried this schema error 3 times. Fixed by building every
  price index as UTC (empty or not), fetching the IMF series over 120 days, and not retrying
  schema errors. The tests had only used non-empty fixtures.

**Rewritten by hand**
- (fill in)

## Day 5 (Sat 27 Dec 2026, done early on 20 Dec): MCP server with cited tools

**Delegated to Claude Code**
- `mcp_server/tools.py`: six data tools (storage, storage vs the 5-year range, LNG, weather,
  flows, prices), free of MCP so the agent and evals can also call them directly. Each returns
  typed rows and citations.
- `mcp_server/server.py`: the tools on the official MCP Python SDK (v2, `MCPServer`), with
  structured output schemas, read-only annotations and argument validation
- `gasdesk mcp {serve,tools,call}` CLI, and tests: unit tests on ArcticDB and an in-process MCP
  client, integration tests on Postgres

**Decisions**
- One citation per dataset per call, with a URL rebuilt for exactly the returned date range,
  rather than every ingestion batch's request URL (a year of storage would cite hundreds of
  overlapping batches). The batch URLs stay in the stores for audit.
- No data is an error result with the stored date range, never an empty table, so the agent has
  nothing to quote and can retry with dates that exist. Same for a store that is down.
- Calls are capped at 400 days to keep the model's context small; summaries belong in tools such
  as `get_storage_vs_five_year`, which reuses the dashboard's tested 5-year-range maths.
- The TTF forward curve tool is left out: there is no free curve data in the stores yet.

**Where the agent was wrong**
- Its first server test expected a bad country code to fail before Postgres was touched, but the
  tool opened the connection first. Country codes are now validated in the tool's input schema.

**Rewritten by hand**
- (fill in)

## Day 6 (Sun 28 Dec 2026, done early on 20 Dec): the cited Gemini agent

**Delegated to Claude Code**
- `agent/loop.py`: plan (JSON, no tools), gather (up to 6 rounds of tool calls), answer, check,
  one revision, then refuse if the check still fails. The model and the tools sit behind two
  small protocols, so tests drive the whole loop with a scripted model and no network.
- `agent/citations.py`: source ids (`S1`, `S2`, ...) for every citation a tool returns, and a
  check that each sentence with a figure cites a known source whose data holds that figure
- `agent/toolbox.py`: the MCP server through an in-process MCP client, with tool schemas passed
  to Gemini as they are; `agent/gemini.py`: the `google-genai` client with retries on 429
- `gasdesk ask` and a Streamlit chat page (`dashboard/chat.py`) that shows the plan and tool calls

**Decisions**
- The agent calls the tools through MCP rather than importing them, so it sees exactly what any
  MCP client sees, error messages included.
- Citations are checked in code, not trusted to the prompt. Allowed derived numbers are limited
  to rounding and the change in one field between consecutive days or across the window; sums
  and averages would need their own tool, so the result is still checkable.
- A draft that fails the check twice is withheld, not shown with a warning: no source, no number.
- Kj deferred the TTF forward curve tool (decision card, 20 Dec). The agent has no curve tool
  yet and says so when asked about the curve or seasonal spreads.
- Each chat question is answered on its own, without the earlier turns: simpler to evaluate,
  and multi-turn memory can come with the morning note.

**Where the agent was wrong**
- (fill in after the first live runs)

**Rewritten by hand**
- (fill in)

## Day 7 (Mon 29 Dec 2026, done early on 20 Dec): RAG over reports and "why did prices move"

**Delegated to Claude Code**
- `ingest/reports.py`: fetch HTML pages and PDFs, extract the main text (stdlib HTML parser that
  drops navigation and footers; `pypdf` page by page), read the title and publication date from
  the catalogue, page metadata, PDF metadata or the URL, and chunk into ~1,200-character
  passages on paragraph and sentence boundaries. Quality checks block cookie walls and
  JavaScript shells (too little text), future dates and bad embeddings.
- `store/embeddings.py`: local embeddings with `fastembed` (bge-small, ONNX on the CPU), and a
  hashing stand-in for tests. `store/reports.py`: pgvector HNSW and Postgres full-text indexes,
  merged with reciprocal rank fusion.
- `search_reports` MCP tool, one citation per document; the citation check grounds figures
  quoted from a passage in that passage's report only.
- `gasdesk why`: a fixed "why did prices move" method (move, fundamentals, news), and five
  report eval questions (four must cite a named report, one must be refused).

**Decisions**
- Local embeddings, not the Gemini embedding API: the free tier is about 20 requests a day,
  and ingest plus every search would eat into it. Unchanged reports are not re-embedded.
- Hybrid search rather than vectors alone: a small embedding model blurs names such as
  "Troll" or "Gate terminal", and full-text search catches them.
- A curated catalogue instead of RSS: GIE, ACER and ENTSO-E have no working news feeds.
  A report with no date the code can find is refused, because an undated passage cannot be
  cited.
- Reports explain and data measures: the prompt tells the agent to take levels and moves
  from the data tools and causes from reports, attributed to the publisher and date.

**Where the agent was wrong**
- Its first end-to-end test answer wrote "between 15 and 17 Dec", and the citation check
  rightly read "15" as an uncited figure. Dates in answers need the month on both days.
- The first real run on Kj's laptop (10 documents, 379 passages, 47 s with the model download,
  19 s for an unchanged re-run) found three gaps: three news pages had no date the code could
  read (ACER prints "7.7.2026", GIE "April 9, 2026" under the headline), search had no
  relevance floor, so "Troll outage" returned six unrelated passages to cite, and passages
  carried running page headers, tables of contents and chart-axis numbers. Fixed with dates
  read from the top of the page, a similarity floor calibrated on real queries (relevant 0.70
  to 0.88, off-topic 0.45 to 0.59) or a keyword match, and a prose filter at chunking.
- An older audit test had its own copy of the test-schema fixture without `public` on the
  search path, so the `vector` type was not found; it now uses the shared fixture.

**Rewritten by hand**
- (fill in)
