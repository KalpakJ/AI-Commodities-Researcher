"""Citations for agent answers: give every tool source an id, then check the answer uses them.

Each citation a tool returns (dataset, first and last date, URL) gets a short id such as `S1`.
The model sees the ids next to the data and must put them after each number, e.g.
"EU storage was 71.2% full on 18 Dec [S1]". `check` then reads the answer sentence by sentence:

- a sentence with a number must cite at least one known source id;
- each number must appear, after rounding, in the data behind the sources it cites, or be a
  figure worked out from one field of that data: its total or average over the rows, or the
  change (absolute or %) from one row to the next or from any row to the latest one. Across the
  sources a sentence cites, the change (absolute or %) between matching totals, averages, first
  or latest values of the same field also counts, so "send-out is 4.0% below last winter
  (328.5 vs 342.2 TWh) [S1, S2]" passes when S1 and S2 are the two seasons.

Report passages (`search_reports`) carry their text: a figure quoted from a passage's `text`
passes when the sentence cites that passage's document. When a result's rows have a `url`, each
source is grounded only in the rows with its URL, so a figure from one report cannot be cited
to another.

Dates, years and spans such as "5-year" or "30 days" are not treated as figures. The check guards
against invented or uncited numbers; it does not prove an answer right (the eval suite does that).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise, permutations
from typing import Any, Final

MONTHS: Final = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
MARKER = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_DATE_PATTERNS: Final = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # 2026-12-18
    re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+" + MONTHS + r"(?:\s+\d{4})?\b", re.IGNORECASE),
    re.compile(r"\b" + MONTHS + r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b", re.IGNORECASE),
    re.compile(r"\b" + MONTHS + r"\s+\d{4}\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*-?\s*(?:day|week|month|year)s?\b", re.IGNORECASE),  # 5-year, 30 days
]
# A figure: optional sign, digits with thousands commas, optional decimals. Not part of a word
# (Q1, S1, H2) and not a year on its own.
NUMBER = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+]?\d+(?:\.\d+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Source:
    id: str
    dataset: str
    first_date: str
    last_date: str
    url: str

    def label(self) -> str:
        span = (
            self.first_date
            if self.first_date == self.last_date
            else (f"{self.first_date} to {self.last_date}")
        )
        return f"{self.dataset}, {span}"


SUMMARY_KINDS: Final = ("sum", "mean", "first", "last")
Summary = tuple[str, str]  # (field, kind), e.g. ("send_out_twh", "sum")


@dataclass
class Registry:
    """Sources seen in tool results, by id, with the numbers behind each one, and each field's
    total, average, first and latest value (for comparisons across sources)."""

    sources: dict[str, Source] = field(default_factory=dict)
    numbers: dict[str, set[float]] = field(default_factory=dict)
    summaries: dict[str, dict[Summary, set[float]]] = field(default_factory=dict)

    def add_result(self, result: Mapping[str, Any]) -> dict[str, Any]:
        """Register a tool result's sources and numbers. Returns the result with an `id` on
        each source, ready to send to the model."""
        rows = result.get("data", [])
        urls = {row.get("url") for row in rows if isinstance(row, Mapping)}
        cited = []
        for citation in result.get("source", []):
            own = [r for r in rows if r.get("url") == citation["url"]]
            rows_for = own if citation["url"] in urls else rows
            values = grounding_values(rows_for) | text_values(rows_for)
            summary = summaries(rows_for)
            source_id = self._id_for(citation)
            self.numbers.setdefault(source_id, set()).update(values)
            kept = self.summaries.setdefault(source_id, {})
            for key, value in summary.items():
                kept.setdefault(key, set()).add(value)
            cited.append({"id": source_id, **citation})
        return {**result, "source": cited}

    def values_for(self, ids: Iterable[str]) -> set[float]:
        """Numbers a sentence citing these sources may quote: each source's own values, plus
        the change and % change between matching summaries of one field across them."""
        ids = list(ids)
        values: set[float] = set().union(*(self.numbers.get(i, set()) for i in ids))
        pooled: dict[Summary, list[float]] = {}
        for source_id in ids:
            for key, found in self.summaries.get(source_id, {}).items():
                pooled.setdefault(key, []).extend(found)
        for pool in pooled.values():
            for a, b in permutations(pool, 2):
                values.add(b - a)
                values.update(pct_change(a, b))
        return values

    def _id_for(self, citation: Mapping[str, Any]) -> str:
        key = (
            str(citation["dataset"]),
            str(citation["first_date"]),
            str(citation["last_date"]),
            str(citation["url"]),
        )
        for source in self.sources.values():
            if (source.dataset, source.first_date, source.last_date, source.url) == key:
                return source.id
        source_id = f"S{len(self.sources) + 1}"
        self.sources[source_id] = Source(source_id, *key)
        return source_id


def _columns(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[float]]:
    columns: dict[str, list[float]] = {}
    for row in rows:
        for name, value in row.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                columns.setdefault(name, []).append(float(value))
    return columns


def pct_change(a: float, b: float) -> list[float]:
    """The % change from a to b, if a is not zero."""
    return [] if a == 0 else [(b - a) / abs(a) * 100]


def grounding_values(rows: Iterable[Mapping[str, Any]]) -> set[float]:
    """Every number in the rows, plus for each field: its total and average, and its change
    (absolute and %) from one row to the next and from every row to the last one. So "down 3.1
    TWh on the day", "328.5 TWh so far this winter" and "down 4.0% on last Friday's 74.67" can
    all be checked."""
    values: set[float] = set()
    for column in _columns(rows).values():
        values.update(column)
        values.update((sum(column), sum(column) / len(column)))
        last = column[-1]
        for a, b in [*pairwise(column), *((v, last) for v in column[:-1])]:
            values.add(b - a)
            values.update(pct_change(a, b))
    return values


TEXT_FIELDS: Final = ("text",)


def text_values(rows: Iterable[Mapping[str, Any]]) -> set[float]:
    """The figures written in the rows' text fields (report passages), as numbers."""
    values: set[float] = set()
    for row in rows:
        for name in TEXT_FIELDS:
            text = row.get(name)
            if isinstance(text, str):
                values.update(float(f.lstrip("+").replace(",", "")) for f in figures(text))
    return values


def summaries(rows: Iterable[Mapping[str, Any]]) -> dict[Summary, float]:
    """Each field's total, average, first and last value over the rows."""
    out: dict[Summary, float] = {}
    for name, column in _columns(rows).items():
        found = (sum(column), sum(column) / len(column), column[0], column[-1])
        out.update({(name, kind): v for kind, v in zip(SUMMARY_KINDS, found, strict=True)})
    return out


def figures(sentence: str) -> list[str]:
    """The numbers in a sentence that are figures, not dates, years, spans or source ids."""
    text = MARKER.sub(" ", sentence)
    for pattern in _DATE_PATTERNS:
        text = pattern.sub(" ", text)
    found = []
    for match in NUMBER.findall(text):
        plain = match.lstrip("+-").replace(",", "")
        if "." not in plain and len(plain) == 4 and 1900 <= int(plain) <= 2100:
            continue  # a year
        found.append(match)
    return found


def matches(figure: str, values: Iterable[float]) -> bool:
    """True if the figure equals one of the values once that value is rounded the same way."""
    plain = figure.lstrip("+-").replace(",", "")
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    target = float(plain)
    tolerance = 0.5 * 10**-decimals + 1e-9
    return any(abs(abs(v) - target) <= tolerance for v in values)


def cited_ids(text: str) -> list[str]:
    """Source ids in the order the text first cites them."""
    ids: list[str] = []
    for group in MARKER.findall(text):
        for source_id in re.split(r"\s*,\s*", group):
            if source_id not in ids:
                ids.append(source_id)
    return ids


def check(answer: str, registry: Registry) -> list[str]:
    """Problems with the answer's citations, one line each. Empty means it passes."""
    issues = []
    for sentence in (s.strip() for s in _SENTENCE_END.split(answer)):
        nums = figures(sentence)
        if not nums:
            continue
        ids = cited_ids(sentence)
        unknown = [i for i in ids if i not in registry.sources]
        if unknown:
            issues.append(f"cites unknown source {', '.join(unknown)}: {sentence!r}")
        known = [i for i in ids if i in registry.sources]
        if not known:
            if not unknown:
                issues.append(f"number(s) {', '.join(nums)} without a source: {sentence!r}")
            continue
        values = registry.values_for(known)
        ungrounded = [n for n in nums if not matches(n, values)]
        if ungrounded:
            issues.append(
                f"number(s) {', '.join(ungrounded)} not found in the data of "
                f"{', '.join(known)}: {sentence!r}"
            )
    return issues
