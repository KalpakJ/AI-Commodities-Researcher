# Backlog

Deferred items to revisit once the core (ingestion, stores, MCP tools, agent, evals) is done.

## TTF forward curve tool

A tool for the TTF forward curve (front month to several seasons out) and seasonal spreads such
as summer-winter. Deferred because there is no free official source: ICE Endex curve data is
paid, and the free Yahoo Finance series only gives the continuous front month. Until then the
agent says it has no forward curve data.

## ENTSOG flows by origin

Split pipeline flows by where the gas comes from, for example Norwegian entry points into
Germany (and Belgium, France, the UK), or Algerian and Azerbaijani entry into Italy. Today
`get_flows` sums each country's flows by the kind of system across the border (transmission,
LNG, storage, ...), so it cannot answer "how much Norwegian gas reached Germany". This needs a
mapping of ENTSOG points to supply origins and a `get_flows` option or a new tool.
