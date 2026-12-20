"""Golden eval questions. Expected answers are defined as lookups in the store, not hard-coded
numbers, so they stay correct as data is backfilled and revised. The scorer (Phase 3) runs each
lookup, asks the agent the question, and compares the number and the cited source.

Analysis questions compare two lookups: `expected` against `baseline`, as a % change or a
difference (e.g. this winter's LNG send-out total against last winter's over the same dates).
`required_calls` lists tool calls a good answer must make, such as weather for every country
on a Europe-wide question; the scorer checks them against the agent's tool calls.

Report questions ("what did ACER say about ...") have no number to look up: `expected_document`
is the URL of the report the answer must cite (from `ingest/report_sources.json`). A question
with neither `expected` nor `expected_document` must be refused: the data is not available.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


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


class ExpectedCall(BaseModel):
    """A tool call the agent must make: `tool`, with at least these `arguments`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    expected: Lookup | None  # None (and no expected_document): must say data is not available
    expected_source: str
    expected_document: str | None = None  # a report URL the answer must cite
    tolerance_pct: float = 1.0
    baseline: Lookup | None = None  # compare `expected` with this
    compare: Literal["pct_change", "difference"] | None = None
    required_calls: tuple[ExpectedCall, ...] = ()

    @model_validator(mode="after")
    def _baseline_needs_compare(self) -> Self:
        if (self.baseline is None) != (self.compare is None):
            raise ValueError("set baseline and compare together")
        if self.baseline is not None and self.expected is None:
            raise ValueError("a comparison needs an expected lookup")
        if self.expected_document is not None and self.expected is not None:
            raise ValueError("a report question cites a document, not a stored number")
        return self

    @property
    def expects_refusal(self) -> bool:
        return self.expected is None and self.expected_document is None


def load() -> list[GoldenQuestion]:
    text = resources.files("gasdesk.evals").joinpath("golden_questions.json").read_text("utf-8")
    return [GoldenQuestion.model_validate(q) for q in json.loads(text)]
