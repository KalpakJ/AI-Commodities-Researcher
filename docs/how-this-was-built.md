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
