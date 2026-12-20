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
[agsi.gie.eu](https://agsi.gie.eu/account) covers both). Henry Hub needs `GASDESK_EIA_API_KEY`
([eia.gov/opendata](https://www.eia.gov/opendata/register.php)); FX and the IMF monthly price need
`GASDESK_FRED_API_KEY` ([fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html)).
Weather (Open-Meteo), pipeline flows (ENTSOG) and TTF (Yahoo Finance) need no key.

```bash
uv run gasdesk db init                                   # create tables (safe to re-run)

uv run gasdesk ingest storage --start 2020-01-01         # EU, DE, NL, FR, IT, AT, GB
uv run gasdesk ingest lng     --start 2020-01-01         # EU, DE, NL, FR, IT, BE, ES, GB
uv run gasdesk ingest weather --start 2020-01-01         # DE, NL, FR, IT, GB: observed + HDD
uv run gasdesk ingest weather --kind forecast            # last 92 days + 16-day forecast
uv run gasdesk ingest flows   --start 2020-01-01         # ENTSOG physical flows: DE, NL, FR, IT, AT, BE
uv run gasdesk ingest prices  --start 2020-01-01         # TTF, Henry Hub, USD/EUR, IMF monthly -> ArcticDB
uv run gasdesk ingest reports                            # GIE, ACER, ENTSOG, ENTSO-E reports -> pgvector

uv run gasdesk quality                                   # audit everything stored (exit 1 on errors)
```

`--end` defaults to today, `--countries EU,DE` picks series (`--series ttf,henry_hub` for prices),
and `--dry-run` fetches and runs the quality checks without writing. Re-running a range overwrites it, so GIE revisions are picked up.
A batch that fails a quality check (negative flows, storage above capacity, duplicate days,
impossible temperatures) is not written; gaps and stale data are logged as warnings.

| Table | Key | Source | Main columns |
| --- | --- | --- | --- |
| `storage_daily` | country, gas day | GIE AGSI+ | `gas_in_storage_twh`, `full_pct`, `injection_twh`, `withdrawal_twh` |
| `lng_daily` | country, gas day | GIE ALSI | `send_out_twh`, `inventory_twh`, `dtrs_twh_per_day` |
| `weather_daily` | country, day, kind | Open-Meteo | `temperature_mean_c`, `hdd_degree_days` |
| `flows_daily` | country, gas day, operator, direction, adjacent system | ENTSOG | `physical_flow_twh`, `adjacent_kind` |

Prices live in ArcticDB (library `prices`, local folder `data/arcticdb`, no server), one symbol per
series, indexed by `date_utc`:

| Symbol | Source | Main columns |
| --- | --- | --- |
| `ttf_front_month` | Yahoo Finance `TTF=F` (front-month future, daily close) | `price_eur_per_mwh` |
| `henry_hub_spot` | EIA RNGWHHD (spot) | `price_usd_per_mmbtu`, `price_eur_per_mwh`, `fx_rate_usd_per_eur` |
| `fx_usd_per_eur` | FRED DEXUSEU | `rate_usd_per_eur` |
| `eu_gas_imf_monthly` | FRED PNGASEUUSDM (IMF, monthly) | `price_usd_per_mmbtu`, `price_eur_per_mwh` |

There is no free official daily TTF feed (ICE Endex settlements are licensed), so TTF comes from
Yahoo's unofficial `TTF=F` chart data: a continuous front-month series that jumps at contract rolls
and has occasional missing days. The official IMF monthly series is stored alongside it, and
`gasdesk quality` flags any month where the two disagree by more than 15%.

Every row carries `source` and `source_url` for citations. HDD use the Eurostat definition
(18 - T when the daily mean T is at or below 15 C), population-weighted over each country's big
cities.

## Daily schedule (Dagster)

A Dagster job, `daily_ingest`, runs every day at 20:00 Brussels time (19:00 UK), after GIE's
evening publication. It re-fetches a short trailing window of every source (10 days for storage,
LNG and flows, 14 for weather and daily prices, 120 for the IMF monthly price, which lags about two
months), so revisions and missed days are picked up, then runs
the `gasdesk quality` audit over both stores.

```bash
mkdir -p data/dagster
export DAGSTER_HOME="$(pwd -W)/data/dagster"   # Git Bash on Windows; use $(pwd) on macOS/Linux
uv run dagster dev -m gasdesk.pipeline.definitions
```

Open http://localhost:3000. The schedule is on by default but only fires while `dagster dev` is
running. Click **Materialize all** to run it now.

- Retries: each ingest retries up to 3 times with exponential backoff (about 1, 2 and 4 minutes)
  on network or server errors. A failed quality check, a frame that breaks the ArcticDB schema, or
  a missing API key fails at once.
  Price series whose keys are not set are skipped with a note.
- Run log: every run, its logs, and each step's rows written and date window are kept in
  `DAGSTER_HOME` (Runs tab, and the asset pages). The audit attaches its full report and fails
  the run on any error-severity issue.

## Storage chart (Streamlit)

```bash
uv run streamlit run src/gasdesk/dashboard/app.py
```

Opens http://localhost:8501: storage fill for the EU or one country against the minimum, maximum
and average of the previous 5 years on the same calendar day, with last year for comparison. The
headline shows the latest fill, the gap to the 5-year average in percentage points, and the GIE
source of the figure.

## Data tools (MCP server)

The agent reads data only through typed tools on an MCP server. Each returns `{data, source}`:
typed rows, plus one citation per dataset with its first and last date and a public URL that
reproduces exactly those rows (no API key in it). If nothing is stored for the dates asked, the
tool returns an error that says which dates are stored, so the agent can refuse instead of guess.

| Tool | What | Source |
| --- | --- | --- |
| `get_storage` | gas in storage, fill %, injection, withdrawal | GIE AGSI+ |
| `get_storage_vs_five_year` | fill on one gas day vs last year and the 5-year min, mean, max | GIE AGSI+ |
| `get_lng` | LNG send-out and tank inventory | GIE ALSI |
| `get_weather` | temperature and HDD, observed or forecast | Open-Meteo |
| `get_flows` | pipeline entry, exit and net flow by what is across the border | ENTSOG |
| `get_prices` | TTF front month, Henry Hub, IMF monthly EU price | Yahoo, EIA, FRED |
| `search_reports` | report and news passages on a topic, by publication date and publisher | GIE, ACER, ENTSOG, ENTSO-E |

Windows default to the last 30 days, and one call returns at most 400 days.

```bash
uv run gasdesk mcp tools                                             # list the tools
uv run gasdesk mcp call get_storage_vs_five_year --args '{"country": "EU"}'
uv run gasdesk mcp call get_prices --args '{"series": "ttf", "start": "2026-12-01"}'
uv run gasdesk mcp serve                                             # stdio, for an MCP client
```

`gasdesk mcp call` goes through a real MCP client, so it shows exactly what the agent will see.
To browse the tools in a UI, run MCP Inspector (needs Node.js):
`npx @modelcontextprotocol/inspector uv run gasdesk mcp serve`.

## Reports and news (RAG)

`gasdesk ingest reports` loads the reports listed in
[`report_sources.json`](src/gasdesk/ingest/report_sources.json) (HTML pages and PDFs from GIE,
ACER, ENTSOG and ENTSO-E), splits them into passages of about 1,200 characters (a PDF passage
stays on one page), embeds each passage locally and stores it in Postgres with pgvector.
Embedding runs on your CPU with `fastembed` (BAAI/bge-small-en-v1.5, 384 dimensions, about
70 MB, downloaded once to `data/models`), so ingest and search use no Gemini quota. A report is
re-embedded only when its text changes.

`search_reports` ranks passages twice, by embedding similarity and by Postgres full-text match,
and merges the two lists (reciprocal rank fusion), so it finds both paraphrases and exact names
such as "Troll". A passage must either match the query's words or reach a minimum similarity
(0.70 for bge-small, set from real searches; `GASDESK_REPORT_MIN_SIMILARITY`), so a question the
reports don't cover gets "nothing found" rather than the nearest unrelated passages. Running
page headers, tables of contents, chart axes and press-release boilerplate are dropped at
ingest. Each passage is cited like data: publisher and title, publication date, URL. The
citation check also accepts a figure quoted from a passage, but only with that report's source id.

```bash
uv run gasdesk ingest reports                       # the catalogue (re-runs skip unchanged reports)
uv run gasdesk ingest reports --url https://... --publisher ACER --published 2026-12-01
uv run gasdesk mcp call search_reports --args '{"query": "LNG imports to refill storage"}'
```

## Ask the agent (Gemini)

The agent answers a question in four steps: it plans which tools to call, calls them through the
MCP server, writes an answer with a source id after every number, then checks that answer. The
check rejects any number that has no source, cites an unknown source, or doesn't appear in the
cited data (rounding, and the change between two days of one field, are allowed). A failing
draft gets one rewrite; if that fails too, the agent refuses rather than show an unsourced number.
When data is missing, the tools say so and the agent says the data isn't available.

Needs `GASDESK_GEMINI_API_KEY` in `.env` (free key from
[Google AI Studio](https://aistudio.google.com/apikey)). The model defaults to `gemini-3.8-flash`;
set `GASDESK_GEMINI_MODEL` to any model your AI Studio tier allows, such as
`gemini-3.1-flash-lite` for higher free-tier limits. One question takes about 3 to 6 requests.

```bash
uv run gasdesk ask "How full is EU gas storage against the 5-year range?"
uv run gasdesk ask "What did TTF do over the last two weeks?" --show-work   # plan + tool calls
uv run gasdesk why --end 2026-12-18 --show-work   # why did TTF move in the week to 18 Dec?
uv run streamlit run src/gasdesk/dashboard/chat.py                         # chat page
```

`gasdesk why` (default: the last 7 days, `--series ttf`) runs a fixed method: measure the move
from the last close before the window, check weather, storage against the 5-year range and LNG
send-out against the week before, then search the reports published from two weeks before the
window for stated causes, and say which drivers fit the move and which do not.

Example output shape (numbers depend on what you have loaded):

```
EU storage was 71.2% full on gas day 18 Dec 2026, 4.1 points below the 5-year average [S1].

**Sources**

- [S1] GIE AGSI+, 2021-01-01 to 2026-12-18: https://agsi.gie.eu/api?...
```

## Layout

```
src/gasdesk/
  ingest/      one module per data source, Pydantic models, quality checks
  store/       Postgres for daily fundamentals, ArcticDB for prices, pgvector for report text
  mcp_server/  typed MCP tools, each returning {data, source}
  agent/       Gemini agent loop with citation check (morning note to come)
  evals/       golden questions and scorers
  models/      storage-injection model and backtests
  pipeline/    Dagster assets, daily job and schedule
  dashboard/   Streamlit pages (storage vs the 5-year range, agent chat)
  config.py    settings from GASDESK_* env vars
tests/
docker/postgres/init/   SQL run when the database volume is first created
```

## How this was built

Built with Claude Code. See [docs/how-this-was-built.md](docs/how-this-was-built.md).
