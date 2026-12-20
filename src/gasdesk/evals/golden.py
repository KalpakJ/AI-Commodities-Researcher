"""Golden eval questions. Expected answers are defined as lookups in the store, not hard-coded
numbers, so they stay correct as data is backfilled and revised. The scorer (Phase 3) runs each
lookup, asks the agent the question, and compares the number and the cited source.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Lookup(BaseModel):
    """The expected answer: `column` of `table` over the rows matching `where`.

    A `where` key ending in `_from` or `_to` is an inclusive bound on that column.
    For `store="arctic"`, `table` is `library/symbol` and rows are matched on `date_utc`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    store: Literal["postgres", "arctic"] = "postgres"
    table: str
    column: str
    where: dict[str, str]
    aggregate: Literal["value", "sum", "mean"] = "value"


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    expected: Lookup | None  # None means the agent must say the data is not available
    expected_source: str
    tolerance_pct: float = 1.0


def load() -> list[GoldenQuestion]:
    text = resources.files("gasdesk.evals").joinpath("golden_questions.json").read_text("utf-8")
    return [GoldenQuestion.model_validate(q) for q in json.loads(text)]
