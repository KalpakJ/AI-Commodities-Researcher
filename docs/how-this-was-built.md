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
