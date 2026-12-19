import importlib

import pytest

import gasdesk
from gasdesk.config import Settings

SUBPACKAGES = ["ingest", "store", "mcp_server", "agent", "evals", "models"]


def test_version() -> None:
    assert gasdesk.__version__ == "0.1.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name: str) -> None:
    module = importlib.import_module(f"gasdesk.{name}")
    assert module.__doc__


def test_settings_read_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GASDESK_DATABASE_URL", "postgresql://u:p@db:5432/x")
    monkeypatch.setenv("GASDESK_GIE_API_KEY", "secret")
    settings = Settings(_env_file=None)
    assert settings.database_url == "postgresql://u:p@db:5432/x"
    assert settings.gie_api_key is not None
    assert settings.gie_api_key.get_secret_value() == "secret"
    assert "secret" not in repr(settings)
