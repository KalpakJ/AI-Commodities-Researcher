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
