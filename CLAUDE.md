# GasDesk

AI research agent for European natural gas. Answers analyst questions from public fundamentals, citing every number.

## Layout
Packages live under `src/gasdesk/`; tests under `tests/`. Postgres + pgvector: `docker compose up -d`.
- `ingest/`: one module per source (gie, entsog, entsoe, openmeteo, prices), Pydantic models, quality checks
- `store/`: ArcticDB time series, pgvector for report text
- `mcp_server/`: typed tools; every tool returns `{data, source}`
- `agent/`: Gemini agent loop (Google Gemini API, free tier), morning-note generator
- `evals/`: golden questions + scorers (numeric accuracy, citation correctness, refusal on missing data)
- `models/`: storage-injection model (HDD + LNG sendout), backtests

## Rules
- Every figure in an agent answer must trace to a tool result with a source. No source, no number.
- Store all timestamps in UTC; gas day is 06:00 to 06:00 CET. Store energy in TWh and prices in EUR/MWh, and name units in column names.
- Run `uv run ruff check && uv run mypy . && uv run pytest` before every commit.
- New data source = ingestion module + quality checks + tests + MCP tool + at least 3 eval questions.

## Glossary
TTF: Dutch gas hub, the EU benchmark price. HDD: heating degree days. Injection season: Apr to Oct; withdrawal: Nov to Mar. AGSI+: GIE's EU storage transparency platform. ALSI: GIE's LNG terminal data.
