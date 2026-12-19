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
