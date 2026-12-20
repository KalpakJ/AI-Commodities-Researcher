"""Canned research workflows: a question template that walks the agent through a fixed method.

"Why did prices move" (`gasdesk why`) asks the agent to:

1. measure the move from the last close before the window to the latest close in it;
2. check the fundamentals over the same window against the week before: Europe-wide weather
   (observed and forecast), EU storage against its 5-year range, EU LNG send-out;
3. search the reports and news published in and just before the window for stated causes
   (outages, policy, outlooks), and cite them by document, date and URL;
4. say which drivers fit the move, which do not, and when the data shows no cause.

The method lives in the system prompt ("How to analyse"); this template fixes the window and
names the steps, so every run asks for the same evidence and the evals can score it.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Final

SERIES_LABELS: Final = {
    "ttf": "TTF front-month price",
    "henry_hub": "Henry Hub spot price",
}
NEWS_LOOKBACK_DAYS: Final = 14  # news a little before the window can explain the move in it


def price_move_question(series: str, start: date, end: date) -> str:
    label = SERIES_LABELS[series]
    news_from = start - timedelta(days=NEWS_LOOKBACK_DAYS)
    return (
        f"Why did the {label} move between {start:%d %B %Y} and {end:%d %B %Y}? "
        f"First measure the move from the last close on or before {start.isoformat()} to the "
        f"latest close up to {end.isoformat()}. Then check Europe-wide weather, EU storage "
        "against the 5-year range and EU LNG send-out over the same days against the week "
        "before. Then search the reports and news published from "
        f"{news_from.isoformat()} to {end.isoformat()} for causes they state. Say which "
        "drivers fit the move and which do not, citing every figure and every report."
    )
