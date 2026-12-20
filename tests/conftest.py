import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest

from gasdesk.config import Settings
from gasdesk.store import postgres

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def no_sleep() -> list[float]:
    """Collects requested sleeps instead of sleeping. Pass `.append` as the sleep function."""
    return []


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    url = os.environ.get("GASDESK_TEST_DATABASE_URL") or Settings().database_url
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with postgres.connect(url) as c:
        c.execute(f"CREATE SCHEMA {schema}".encode())
        c.execute(f"SET search_path TO {schema}".encode())
        try:
            postgres.apply_schema(c)
            yield c
        finally:
            c.rollback()
            c.execute(f"DROP SCHEMA {schema} CASCADE".encode())
            c.commit()
