import json
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def no_sleep() -> list[float]:
    """Collects requested sleeps instead of sleeping. Pass `.append` as the sleep function."""
    return []
