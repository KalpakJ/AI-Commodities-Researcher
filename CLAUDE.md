# GasDesk

AI research agent for European natural gas. Answers analyst questions from public fundamentals, citing every number.

## Layout
Packages live under `src/gasdesk/`; tests under `tests/`. Postgres + pgvector: `docker compose up -d`. ArcticDB needs no server: it is a local LMDB folder (`GASDESK_ARCTIC_URI`, default `lmdb://data/arcticdb?map_size=2GB`; keep `map_size` small, Windows allocates it on disk).
- `ingest/`: one module per source (gie, entsog, entsoe, openmeteo, prices, reports), Pydantic models, per-batch quality checks (`quality.py`); `audit.py` checks across sources (`gasdesk quality`)
- `store/`: two stores. Postgres (`postgres.py`, `schema.sql`) holds daily fundamentals: storage, LNG, weather, pipeline flows. ArcticDB (`arctic.py`) holds prices and the analysis layer. pgvector (in Postgres, `reports.py`) holds report passages, embedded locally (`embeddings.py`, fastembed; tests use `HashEmbedder`, never a network model).
- `mcp_server/`: typed tools; every tool returns `{data, source}`
- `agent/`: Gemini agent loop (Google Gemini API, free tier), canned workflows (`workflows.py`: why did prices move), morning-note generator
- `evals/`: golden questions + scorers (numeric accuracy, citation correctness, refusal on missing data)
- `models/`: storage-injection model (HDD + LNG sendout), backtests
- `pipeline/`: Dagster assets (one per source + quality audit), daily job and schedule (`tasks.py` holds the Dagster-free logic)
- `dashboard/`: Streamlit pages; maths in plain modules (`storage.py`), UI in `app.py`

## Rules
- Every figure in an agent answer must trace to a tool result with a source. No source, no number.
- Store all timestamps in UTC; gas day is 06:00 to 06:00 CET. Store energy in TWh and prices in EUR/MWh, and name units in column names.
- ArcticDB frames: a sorted, unique, UTC `DatetimeIndex` named `date_utc` (daily data at 00:00 UTC), a unit suffix on every numeric column, and `source` + `source_url` columns. `store.arctic.validate` enforces this.
- Run `uv run ruff check && uv run mypy . && uv run pytest` before every commit.
- New data source = ingestion module + quality checks + tests + MCP tool + at least 3 eval questions.

## Glossary
TTF: Dutch gas hub, the EU benchmark price. HDD: heating degree days. Injection season: Apr to Oct; withdrawal: Nov to Mar. AGSI+: GIE's EU storage transparency platform. ALSI: GIE's LNG terminal data.
