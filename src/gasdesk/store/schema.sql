-- GasDesk Postgres schema for daily fundamentals. Idempotent: safe to run on every start.
-- Conventions: timestamps are timestamptz in UTC; energy in TWh; unit in every column name.
-- Every row carries `source` and `source_url` so the agent can cite it.

CREATE TABLE IF NOT EXISTS storage_daily (
    country_code                    text        NOT NULL,  -- ISO-2, GB for the UK, EU aggregate
    gas_day                         date        NOT NULL,  -- gas day 06:00-06:00 CET
    gas_day_start_utc               timestamptz NOT NULL,
    gas_in_storage_twh              double precision,
    working_gas_volume_twh          double precision,
    full_pct                        double precision,
    injection_twh                   double precision,
    withdrawal_twh                  double precision,
    net_withdrawal_twh              double precision,
    injection_capacity_twh_per_day  double precision,
    withdrawal_capacity_twh_per_day double precision,
    consumption_twh                 double precision,      -- annual consumption reference
    status                          text,                  -- GIE: E estimated, C confirmed, N no data
    published_at_utc                timestamptz,
    source                          text        NOT NULL,
    source_url                      text        NOT NULL,
    ingested_at_utc                 timestamptz NOT NULL,
    PRIMARY KEY (country_code, gas_day)
);

CREATE TABLE IF NOT EXISTS lng_daily (
    country_code                    text        NOT NULL,
    gas_day                         date        NOT NULL,
    gas_day_start_utc               timestamptz NOT NULL,
    send_out_twh                    double precision,
    inventory_twh                   double precision,
    inventory_lng_1000m3            double precision,
    dtmi_twh                        double precision,      -- declared total maximum inventory
    dtrs_twh_per_day                double precision,      -- declared total reference send-out
    contracted_capacity_twh_per_day double precision,
    available_capacity_twh_per_day  double precision,
    status                          text,
    published_at_utc                timestamptz,
    source                          text        NOT NULL,
    source_url                      text        NOT NULL,
    ingested_at_utc                 timestamptz NOT NULL,
    PRIMARY KEY (country_code, gas_day)
);

CREATE TABLE IF NOT EXISTS weather_daily (
    country_code       text        NOT NULL,
    day                date        NOT NULL,              -- local calendar day
    kind               text        NOT NULL CHECK (kind IN ('observed', 'forecast')),
    temperature_mean_c double precision NOT NULL,         -- population-weighted
    hdd_degree_days    double precision NOT NULL,         -- Eurostat: 18 - T if T <= 15 C
    cities_used        integer     NOT NULL,
    source             text        NOT NULL,
    source_url         text        NOT NULL,
    ingested_at_utc    timestamptz NOT NULL,
    PRIMARY KEY (country_code, day, kind)
);

CREATE TABLE IF NOT EXISTS flows_daily (
    country_code          text        NOT NULL,
    gas_day               date        NOT NULL,
    gas_day_start_utc     timestamptz NOT NULL,
    balancing_zone        text        NOT NULL,              -- ENTSOG bzKey ('' if none)
    operator_key          text        NOT NULL,              -- TSO ('' if none)
    operator_label        text,
    direction             text        NOT NULL CHECK (direction IN ('entry', 'exit')),
    adjacent_system_key   text        NOT NULL,              -- e.g. TransmissionNO, LNG, Storage
    adjacent_system_label text,
    adjacent_kind         text        NOT NULL,              -- transmission, lng, storage, ...
    physical_flow_twh     double precision,                  -- energy that flowed that gas day
    flow_status           text,                              -- ENTSOG: Confirmed, Provisional
    published_at_utc      timestamptz,
    source                text        NOT NULL,
    source_url            text        NOT NULL,
    ingested_at_utc       timestamptz NOT NULL,
    PRIMARY KEY (country_code, gas_day, balancing_zone, operator_key, direction,
                 adjacent_system_key)
);

-- Report text for retrieval (RAG): GIE, ACER, ENTSOG and ENTSO-E reports and news.
-- One row per document; its passages carry a 384-dim embedding (store/embeddings.py) and a
-- full-text index, and search combines the two. `source` is the publisher.
CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;

CREATE TABLE IF NOT EXISTS report_documents (
    source_url      text        PRIMARY KEY,
    source          text        NOT NULL,              -- publisher: GIE, ACER, ENTSOG, ENTSO-E
    title           text        NOT NULL,
    published_on    date        NOT NULL,
    content_type    text        NOT NULL CHECK (content_type IN ('html', 'pdf')),
    content_sha256  text        NOT NULL,              -- of the extracted text: skip re-embedding
    text_chars      integer     NOT NULL,
    pages           integer     NOT NULL,
    embedding_model text        NOT NULL,
    ingested_at_utc timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS report_chunks (
    source_url  text    NOT NULL REFERENCES report_documents (source_url) ON DELETE CASCADE,
    chunk_no    integer NOT NULL,
    page        integer,                               -- 1-based PDF page; NULL for HTML
    text        text    NOT NULL,
    embedding   vector(384) NOT NULL,
    text_search tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    PRIMARY KEY (source_url, chunk_no)
);

CREATE INDEX IF NOT EXISTS report_chunks_embedding_idx
    ON report_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS report_chunks_text_search_idx
    ON report_chunks USING gin (text_search);
CREATE INDEX IF NOT EXISTS report_documents_published_on_idx
    ON report_documents (published_on);
