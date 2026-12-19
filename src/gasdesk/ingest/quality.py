"""Data-quality checks run on every batch before it is written to the store.

A check returns a list of issues. Issues with severity "error" block the write; "warning"
issues are logged and the batch is still stored.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class QualityIssue:
    check: str
    severity: Severity
    message: str


class QualityError(RuntimeError):
    """Raised when a batch fails an error-severity quality check."""

    def __init__(self, issues: Sequence[QualityIssue]) -> None:
        self.issues = list(issues)
        lines = "\n".join(f"  [{i.check}] {i.message}" for i in self.issues)
        super().__init__(f"{len(self.issues)} data-quality error(s):\n{lines}")


def errors(issues: Iterable[QualityIssue]) -> list[QualityIssue]:
    return [i for i in issues if i.severity == "error"]


def check_unique[T](rows: Sequence[T], key: Callable[[T], Hashable]) -> list[QualityIssue]:
    counts = Counter(key(r) for r in rows)
    dupes = sorted((k for k, n in counts.items() if n > 1), key=str)
    if not dupes:
        return []
    return [QualityIssue("unique_key", "error", f"duplicate keys: {dupes[:5]}")]


def check_no_gaps(
    days_by_series: dict[str, set[date]], start: date, end: date
) -> list[QualityIssue]:
    """Every series should have a row for every day in [start, end]."""
    expected = {start + timedelta(days=n) for n in range((end - start).days + 1)}
    issues = []
    for series, days in sorted(days_by_series.items()):
        missing = sorted(expected - days)
        if missing:
            issues.append(
                QualityIssue(
                    "no_gaps",
                    "warning",
                    f"{series}: {len(missing)} missing day(s), first {missing[0].isoformat()}",
                )
            )
    return issues


def check_range[T](
    rows: Sequence[T],
    field: str,
    lo: float | None,
    hi: float | None,
    label: Callable[[T], str],
    severity: Severity = "error",
) -> list[QualityIssue]:
    """Values of `field` must lie in [lo, hi]; None values are skipped."""
    bad = []
    for row in rows:
        value = getattr(row, field)
        if value is None:
            continue
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            bad.append(f"{label(row)}={value}")
    if not bad:
        return []
    return [
        QualityIssue(
            f"range:{field}",
            severity,
            f"{len(bad)} value(s) outside [{lo}, {hi}]: {', '.join(bad[:5])}",
        )
    ]


def check_fresh(
    latest: date | None, today: date, max_lag_days: int, series: str
) -> list[QualityIssue]:
    """The newest row should be at most `max_lag_days` old (only checked for recent pulls)."""
    if latest is None:
        return [QualityIssue("fresh", "warning", f"{series}: no rows returned")]
    lag = (today - latest).days
    if lag > max_lag_days:
        return [
            QualityIssue(
                "fresh",
                "warning",
                f"{series}: latest day {latest.isoformat()} is {lag} days old (max {max_lag_days})",
            )
        ]
    return []
