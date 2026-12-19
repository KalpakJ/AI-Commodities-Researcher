# GasDesk

An open-source AI research agent for European natural gas. It answers analyst questions
("why did TTF rally this week?") from public fundamental data (storage, weather, LNG and pipeline
flows, TTF and Henry Hub prices) and cites a source for every number. An eval suite in CI checks
the answers.

Work in progress: this is the repo foundation. See [CLAUDE.md](CLAUDE.md) for the layout and rules.

## Architecture

![GasDesk architecture: public data sources flow through Dagster ingestion into ArcticDB and pgvector, an MCP server exposes typed tools to a Gemini agent tested by an eval suite, and the agent serves a chat page, CLI and morning note](docs/architecture.png)

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync                      # Python 3.12 + dependencies
cp .env.example .env         # fill in API keys
docker compose up -d --wait  # Postgres 17 with pgvector

uv run ruff check && uv run mypy . && uv run pytest
```

## Load the data

Storage (GIE AGSI+) and LNG (GIE ALSI) need `GASDESK_GIE_API_KEY` in `.env` (one free key from
[agsi.gie.eu](https://agsi.gie.eu/account) covers both). Weather (Open-Meteo) needs no key.

```bash
uv run gasdesk db init                                   # create tables (safe to re-run)

uv run gasdesk ingest storage --start 2020-01-01         # EU, DE, NL, FR, IT, AT, GB
uv run gasdesk ingest lng     --start 2020-01-01         # EU, DE, NL, FR, IT, BE, ES, GB
uv run gasdesk ingest weather --start 2020-01-01         # DE, NL, FR, IT, GB: observed + HDD
uv run gasdesk ingest weather --kind forecast            # last 92 days + 16-day forecast
```

`--end` defaults to today, `--countries EU,DE` picks series, and `--dry-run` fetches and runs the
quality checks without writing. Re-running a range overwrites it, so GIE revisions are picked up.
A batch that fails a quality check (negative flows, storage above capacity, duplicate days,
impossible temperatures) is not written; gaps and stale data are logged as warnings.

| Table | Key | Source | Main columns |
| --- | --- | --- | --- |
| `storage_daily` | country, gas day | GIE AGSI+ | `gas_in_storage_twh`, `full_pct`, `injection_twh`, `withdrawal_twh` |
| `lng_daily` | country, gas day | GIE ALSI | `send_out_twh`, `inventory_twh`, `dtrs_twh_per_day` |
| `weather_daily` | country, day, kind | Open-Meteo | `temperature_mean_c`, `hdd_degree_days` |

Every row carries `source` and `source_url` for citations. HDD use the Eurostat definition
(18 - T when the daily mean T is at or below 15 C), population-weighted over each country's big
cities.

## Layout

```
src/gasdesk/
  ingest/      one module per data source, Pydantic models, quality checks
  store/       ArcticDB time series, pgvector for report text
  mcp_server/  typed MCP tools, each returning {data, source}
  agent/       Gemini agent loop, morning-note generator
  evals/       golden questions and scorers
  models/      storage-injection model and backtests
  config.py    settings from GASDESK_* env vars
tests/
docker/postgres/init/   SQL run when the database volume is first created
```

## How this was built

Built with Claude Code. See [docs/how-this-was-built.md](docs/how-this-was-built.md).
