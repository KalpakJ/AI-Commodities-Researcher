"""The agent loop end to end: a scripted model, the real MCP server, no network."""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from typing import Any

import anyio
import psycopg
import pytest
from google.genai import types

from gasdesk import cli
from gasdesk.agent import loop, toolbox
from gasdesk.agent.gemini import GeminiError, describe_api_error
from gasdesk.agent.loop import Answer
from gasdesk.config import Settings
from gasdesk.mcp_server import server, tools
from gasdesk.store.arctic import TimeSeriesStore

TODAY = date(2026, 12, 18)
PLAN = json.dumps({"steps": [{"tool": "get_prices", "purpose": "TTF over the last days"}]})
TTF_CALL = {"get_prices": {"series": "ttf", "start": "2026-12-16"}}
CITED = "TTF closed at 29.8 EUR/MWh on 17 Dec 2026, down 1.4 from the day before [S1]."

Turn = str | dict[str, dict[str, Any]]  # model text, or tool calls {name: args}


class ScriptedModel:
    """Replies with the next scripted turn and records what it was sent."""

    def __init__(self, *turns: Turn) -> None:
        self.turns = list(turns)
        self.requests: list[tuple[list[types.Content], types.GenerateContentConfig]] = []

    async def generate(
        self, contents: Sequence[types.Content], config: types.GenerateContentConfig
    ) -> types.Content:
        self.requests.append((list(contents), config))
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return types.Content(role="model", parts=[types.Part.from_text(text=turn)])
        parts = [types.Part.from_function_call(name=n, args=a) for n, a in turn.items()]
        return types.Content(role="model", parts=parts)


@contextmanager
def postgres_down() -> Iterator[tools.Conn]:
    raise psycopg.OperationalError("connection refused")
    yield  # pragma: no cover


@pytest.fixture
def backends(price_store: TimeSeriesStore) -> server.Backends:
    return server.Backends(connect=postgres_down, store=lambda: price_store, today=lambda: TODAY)


def ask(model: ScriptedModel, backends: server.Backends, question: str = "TTF?") -> Answer:
    steps: list[str] = []
    answer = anyio.run(toolbox.ask, question, model, backends, steps.append)
    assert steps[0].startswith("Plan:")
    return answer


def function_responses(model: ScriptedModel) -> list[dict[str, Any]]:
    contents, _ = model.requests[-1]
    return [
        p.function_response.response or {}
        for c in contents
        for p in c.parts or []
        if p.function_response is not None
    ]


def test_cited_answer(backends: server.Backends) -> None:
    model = ScriptedModel(PLAN, TTF_CALL, CITED)
    answer = ask(model, backends)

    assert not answer.refused
    assert answer.plan.steps[0].tool == "get_prices"
    assert answer.tool_calls == [loop.ToolCall("get_prices", TTF_CALL["get_prices"], ok=True)]
    assert [s.dataset for s in answer.sources] == ["Yahoo Finance TTF=F"]
    assert "[S1] Yahoo Finance TTF=F, 2026-12-16 to 2026-12-17: https://" in answer.markdown()
    # The model saw the source id next to the data it came with.
    (response,) = function_responses(model)
    assert response["source"][0]["id"] == "S1"
    assert [row["price_eur_per_mwh"] for row in response["data"]] == [31.2, 29.8]
    # Planning asks for JSON without tools; gathering offers the six MCP tools.
    plan_config, gather_config = model.requests[0][1], model.requests[1][1]
    assert plan_config.response_mime_type == "application/json"
    assert plan_config.tools is None
    assert gather_config.tools is not None
    offered = gather_config.tools[0]
    assert isinstance(offered, types.Tool)
    declared = offered.function_declarations or []
    assert len(declared) == 7
    assert "18 December 2026" in str(gather_config.system_instruction)


def test_missing_data_is_reported_not_guessed(backends: server.Backends) -> None:
    model = ScriptedModel(
        PLAN, {"get_storage": {"country": "EU"}}, "EU storage data is not available right now."
    )
    answer = ask(model, backends, "How full is EU storage?")

    assert not answer.refused
    assert answer.sources == []
    assert answer.markdown() == "EU storage data is not available right now."
    assert not answer.tool_calls[0].ok
    assert "Postgres store is unavailable" in (answer.tool_calls[0].error or "")
    assert "error" in function_responses(model)[0]


def test_uncited_draft_is_revised(backends: server.Backends) -> None:
    model = ScriptedModel(PLAN, TTF_CALL, "TTF closed at 29.8 EUR/MWh.", CITED)
    answer = ask(model, backends)

    assert not answer.refused
    assert answer.text == CITED
    revise = model.requests[-1][0][-1].parts or []
    assert "29.8 without a source" in (revise[0].text or "")


def test_invented_number_is_refused(backends: server.Backends) -> None:
    invented = "TTF closed at 45 EUR/MWh [S1]."
    model = ScriptedModel(PLAN, TTF_CALL, invented, invented)
    answer = ask(model, backends)

    assert answer.refused
    assert answer.text == loop.REFUSAL
    assert answer.sources == []
    assert "45 not found" in answer.issues[0]


def test_tool_rounds_are_capped(backends: server.Backends) -> None:
    turns: list[Turn] = [PLAN, *[TTF_CALL] * loop.MAX_TOOL_ROUNDS, CITED]
    model = ScriptedModel(*turns)
    answer = ask(model, backends)

    assert len(answer.tool_calls) == loop.MAX_TOOL_ROUNDS
    final = model.requests[-1][1].tool_config
    assert final is not None
    assert final.function_calling_config is not None
    assert final.function_calling_config.mode == types.FunctionCallingConfigMode.NONE
    assert answer.sources[0].id == "S1"  # the same rows each time keep one id


def test_bad_plan_and_unknown_tool_do_not_stop_the_agent(backends: server.Backends) -> None:
    model = ScriptedModel("not json", {"get_curve": {}}, "There is no forward curve tool yet.")
    answer = ask(model, backends)

    assert answer.plan.steps == []
    assert answer.tool_calls[0].error == "unknown tool 'get_curve'; use one of the declared tools"


def test_cli_ask(
    backends: server.Backends,
    price_store: TimeSeriesStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GASDESK_ARCTIC_URI", price_store.uri)
    monkeypatch.setattr(cli, "gemini_model", lambda _: ScriptedModel(PLAN, TTF_CALL, CITED))
    assert cli.main(["ask", "What did TTF do?", "--show-work"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith(CITED)
    assert "Yahoo Finance TTF=F" in captured.out
    assert "Calling get_prices" in captured.err


def test_cli_ask_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GASDESK_GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "Settings", lambda: Settings(_env_file=None))
    assert cli.main(["ask", "anything"]) == 2


TOOL_NAMES = {
    "get_storage",
    "get_storage_vs_five_year",
    "get_lng",
    "get_weather",
    "get_flows",
    "get_prices",
    "search_reports",
}


def test_plan_is_limited_to_declared_tools(backends: server.Backends) -> None:
    model = ScriptedModel(PLAN, TTF_CALL, CITED)
    ask(model, backends)

    contents, config = model.requests[0]
    schema = config.response_json_schema
    assert isinstance(schema, dict)
    assert set(schema["$defs"]["PlanStep"]["properties"]["tool"]["enum"]) == TOOL_NAMES
    prompt = contents[0].parts[0].text if contents[0].parts else ""
    assert prompt is not None
    for name in TOOL_NAMES:
        assert f"- {name}: " in prompt
    assert "get_pipeline_flows" not in prompt


def test_plan_drops_tools_that_do_not_exist(backends: server.Backends) -> None:
    plan = json.dumps(
        {
            "approach": "latest close vs last Friday's",
            "steps": [
                {"tool": "get_pipeline_flows", "purpose": "Norwegian flows"},
                {"tool": "get_prices", "purpose": "TTF from 2026-12-08"},
            ],
        }
    )
    steps: list[str] = []
    model = ScriptedModel(plan, TTF_CALL, CITED)
    answer = anyio.run(toolbox.ask, "Why did TTF move?", model, backends, steps.append)

    assert [s.tool for s in answer.plan.steps] == ["get_prices"]
    assert answer.plan.approach == "latest close vs last Friday's"
    assert "Plan named unknown tool(s) get_pipeline_flows; dropped" in steps
    assert any(s.startswith("Plan: get_prices") and "Approach: latest close" in s for s in steps)


def test_system_prompt_teaches_the_comparisons() -> None:
    prompt = " ".join(loop.system_prompt(TODAY).split())
    assert "previous week's last close" in prompt
    assert "cumulative totals over matching windows" in prompt
    assert "DE, FR, IT, NL and GB" in prompt
    assert "never present one country's weather as Europe's" in prompt


def test_week_on_week_answer_passes_the_check(backends: server.Backends) -> None:
    week = {"get_prices": {"series": "ttf", "start": "2026-12-08", "end": "2026-12-17"}}
    text = (
        "TTF closed at 29.8 EUR/MWh on 17 Dec 2026, down 1.0% from 30.1 on 15 Dec, "
        "the first close in the window [S1]."
    )
    answer = ask(ScriptedModel(PLAN, week, text), backends)

    assert not answer.refused, answer.issues
    assert answer.text == text


def test_season_comparison_across_two_calls_passes_the_check(backends: server.Backends) -> None:
    calls = {"get_prices": {"series": "ttf", "start": "2026-12-15", "end": "2026-12-15"}}
    later = {"get_prices": {"series": "ttf", "start": "2026-12-16", "end": "2026-12-17"}}
    # S1 averages 30.1, S2 averages 30.5: S2 is 1.3% above S1.
    text = "The average close was 30.5 EUR/MWh against 30.1, 1.3% higher [S1, S2]."
    answer = ask(ScriptedModel(PLAN, calls, later, text), backends)

    assert not answer.refused, answer.issues
    assert [s.id for s in answer.sources] == ["S1", "S2"]


class FailingModel:
    """Fails like Gemini does when the free-tier quota is used up."""

    async def generate(
        self, contents: Sequence[types.Content], config: types.GenerateContentConfig
    ) -> types.Content:
        raise GeminiError(describe_api_error(429, "You exceeded your current quota.", "PerDay"))


def test_model_error_is_not_wrapped_in_exception_groups(backends: server.Backends) -> None:
    with pytest.raises(GeminiError, match="daily quota"):
        anyio.run(toolbox.ask, "TTF?", FailingModel(), backends, None)


def test_cli_ask_reports_a_model_error_in_one_line(
    backends: server.Backends,
    price_store: TimeSeriesStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("GASDESK_ARCTIC_URI", price_store.uri)
    monkeypatch.setattr(cli, "gemini_model", lambda _: FailingModel())
    assert cli.main(["ask", "What did TTF do?"]) == 1
    assert capsys.readouterr().out == ""
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert "\n" not in errors[0].getMessage()
    assert "midnight Pacific" in errors[0].getMessage()
    assert "Traceback" not in caplog.text
