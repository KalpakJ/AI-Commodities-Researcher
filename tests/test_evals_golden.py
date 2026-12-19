import re
from collections import Counter

from gasdesk.evals import golden
from gasdesk.store.postgres import schema_sql


def table_columns() -> dict[str, set[str]]:
    tables: dict[str, set[str]] = {}
    for name, body in re.findall(
        r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", schema_sql(), re.S
    ):
        tables[name] = {line.split()[0] for line in body.splitlines() if line.strip()} - {"PRIMARY"}
    return tables


def test_ids_are_unique() -> None:
    ids = [q.id for q in golden.load()]
    assert len(ids) == len(set(ids))


def test_lookups_reference_real_columns() -> None:
    tables = table_columns()
    for q in golden.load():
        if q.expected is None:
            continue
        cols = tables[q.expected.table]
        assert q.expected.column in cols, q.id
        for key in q.expected.where:
            assert key.removesuffix("_from").removesuffix("_to") in cols, (q.id, key)


def test_at_least_three_questions_per_source() -> None:
    counts = Counter(q.expected_source for q in golden.load())
    assert all(counts[s] >= 3 for s in ("GIE AGSI+", "GIE ALSI", "Open-Meteo")), counts
