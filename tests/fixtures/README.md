# Test fixtures

Hand-written API responses that follow the documented response shapes. They are not recordings:
the build sandbox could not reach the GIE or Open-Meteo hosts. Values are realistic but made up.

- `agsi_de_page1.json`, `agsi_de_page2.json`: GIE AGSI+ country aggregate, two pages
  (shape from GIE API documentation v013, section 2.3.1; numbers arrive as strings, `-` = missing)
- `alsi_eu.json`: GIE ALSI EU aggregate (section 2.4.1; `inventory` and `dtmi` are nested)
- `openmeteo_archive_nl.json`: Open-Meteo archive, multi-location request (one object per city)

To swap in real recordings, save the raw JSON of a real response over these files and update
the expected values in the tests.

Prices and flows (added Mon 22 Dec; also hand-written, the sandbox could not reach these hosts):

- `yahoo_ttf.json`: Yahoo Finance v8 chart for `TTF=F`, daily bars (`timestamp` is the bar start in
  epoch seconds; one `close` is null, as Yahoo sends for a missing bar)
- `eia_henry_hub.json`: EIA API v2 `natural-gas/pri/fut/data`, series RNGWHHD (values arrive as
  numbers or strings)
- `fred_dexuseu.json`, `fred_exuseu.json`, `fred_pngaseuusdm.json`: FRED `series/observations`
  (`.` marks a missing value)
- `entsog_de.json`: ENTSOG `aggregatedData` for Germany, physical flow, 3 gas days, in kWh/d. The
  field names follow the API manual and the open-source entsog-py client; the adjacent-system keys
  and values are made up. Replace with a real recording after the first live run.
