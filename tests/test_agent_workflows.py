from datetime import date

import pytest

from gasdesk import cli
from gasdesk.agent import workflows
from gasdesk.config import Settings


def test_price_move_question_names_the_window_and_every_step() -> None:
    q = workflows.price_move_question("ttf", date(2026, 12, 11), date(2026, 12, 18))
    assert "TTF front-month price" in q
    assert "between 11 December 2026 and 18 December 2026" in q
    assert "on or before 2026-12-11" in q
    assert "5-year range" in q
    assert "LNG send-out" in q
    assert "published from 2026-11-27 to 2026-12-18" in q  # two weeks of news before the window


def test_why_runs_the_agent_on_the_default_week(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def fake_run(question: str, show_work: bool, settings: Settings) -> int:
        asked.append(question)
        return 0

    monkeypatch.setattr(cli, "_run_agent", fake_run)
    assert cli.main(["why", "--end", "2026-12-18"]) == 0
    assert "between 11 December 2026 and 18 December 2026" in asked[0]


def test_why_rejects_an_empty_window() -> None:
    assert cli.main(["why", "--start", "2026-12-18", "--end", "2026-12-18"]) == 2
