"""The research agent: plan, call data tools, answer with a citation on every number.

One question runs in four steps:

1. Plan: the model lists which tools it will call and why (JSON, no tool calls yet).
2. Gather: the model calls tools, up to `MAX_TOOL_ROUNDS` rounds. Each result's sources get ids
   (`S1`, `S2`, ...) from a `Registry`, and errors such as "no data stored" go back as text.
3. Answer: the model writes the answer, putting source ids after each number.
4. Check: `citations.check` looks for uncited or unsupported numbers. If it finds any, the model
   gets one chance to fix them (it may call tools again). If the fix still fails the check, the
   agent refuses rather than show an uncited number: no source, no number.

The model and the tools are behind two small protocols, so tests run the whole loop with a
scripted model and no network.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final, Protocol

from google.genai import types
from pydantic import BaseModel, Field

from gasdesk.agent import citations
from gasdesk.agent.citations import Registry, Source

MAX_TOOL_ROUNDS: Final = 6  # model turns that may call tools, per attempt
MAX_REVISIONS: Final = 1  # extra attempts after the citation check fails

REFUSAL: Final = (
    "I can't give a sourced answer to this, so I won't quote any numbers. "
    "Every figure must come from a cited GasDesk dataset, and this draft didn't pass that check."
)


class PlanStep(BaseModel):
    tool: str = Field(description="Tool to call: one of the declared tool names.")
    purpose: str = Field(description="What this call is for, with its dates, in a few words.")


class Plan(BaseModel):
    approach: str = Field(
        default="",
        description="How the answer will compare the figures: which windows and baselines, "
        "e.g. latest close vs the previous Friday's, or this winter's total vs last winter's "
        "over the same dates.",
    )
    steps: list[PlanStep] = Field(description="Tool calls in order. Empty if no data is needed.")


def plan_schema(tool_names: Sequence[str]) -> dict[str, Any]:
    """The plan's JSON schema, with `tool` limited to the declared tools so the model cannot
    plan a call to a tool that does not exist."""
    schema = Plan.model_json_schema()
    if tool_names:
        schema["$defs"]["PlanStep"]["properties"]["tool"]["enum"] = list(tool_names)
    return schema


class Model(Protocol):
    """One model turn: the conversation so far in, the model's reply out."""

    async def generate(
        self, contents: Sequence[types.Content], config: types.GenerateContentConfig
    ) -> types.Content: ...


class Toolbox(Protocol):
    """The data tools: declarations for the model, and a way to call one."""

    def declarations(self) -> list[types.FunctionDeclaration]: ...

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        """(True, {data, source}) or (False, error text)."""
        ...


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    ok: bool
    error: str | None = None


@dataclass
class Answer:
    question: str
    text: str
    plan: Plan
    sources: list[Source]  # the ones the text cites, in order of first use
    tool_calls: list[ToolCall] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)  # citation problems in the last draft
    refused: bool = False  # True if the agent withheld the draft for failing the check

    def markdown(self) -> str:
        """The answer followed by its numbered sources, for the CLI and the chat page."""
        if not self.sources:
            return self.text
        lines = [f"- [{s.id}] {s.label()}: {s.url}" for s in self.sources]
        return self.text + "\n\n**Sources**\n\n" + "\n".join(lines)


def system_prompt(today: date) -> str:
    return f"""You are GasDesk, a research assistant for European natural gas analysts.
Today is {today:%A %d %B %Y} (UTC).

Answer only from the tools' results. Rules:
- Every number you write must come from a tool result and be followed, before the full stop, by
  the ids of the sources it came from, e.g. "EU storage was 71.2% full on 18 Dec 2026 [S1]."
  Use the ids given in each result's `source` list; cite several like [S1, S2].
- Quote numbers as the data gives them (rounding is fine). The only numbers you may work out
  are, for one field: its total or daily average over the rows of one result; its change or %
  change from one row to the next, or from any earlier row to the latest; and the change or %
  change between the totals, averages or latest values of two results (e.g. this winter and
  last winter). Cite every source used.
- If a tool says the data is not stored, say that the data is not available, with no estimate.
  Never use numbers from memory. If no tool covers the question, say so: for example there is
  no forward curve or seasonal spread data yet, only the TTF front month.
- Units: energy in TWh, prices in EUR/MWh (Henry Hub also USD/MMBtu), temperatures in C. Storage,
  LNG and flow dates are gas days (06:00 to 06:00 CET).

How to analyse:
- Moves over a period ("this week", "on the month", "since"): measure from the last value
  before the period to the latest one. For "this week", compare the latest close with the
  previous week's last close (usually last Friday), not with this Monday, and fetch prices from
  at least 10 days back so that close is included. Give both closes, their dates and the % move,
  then the path within the week if it matters.
- Comparing seasons or years ("vs last winter", "so far this year"): compare cumulative totals
  over matching windows, with one call per season over the same calendar dates (gas-market
  winter runs 1 Oct to 31 Mar, summer 1 Apr to 30 Sep). Give each total, the % difference and
  the daily averages. Lead with the season-to-date total; if a shorter window such as this month
  points the other way, say so. Never judge a trend from one or two single days.
- Europe-wide questions: use country EU for storage and LNG. Weather has no EU total, so call
  get_weather for each of DE, FR, IT, NL and GB, and say which countries you used; never present
  one country's weather as Europe's. Flows are per country only.
- Price drivers ("why did TTF move"): first measure the move as above, then check the
  fundamentals over the same window, against the week before: Europe-wide weather (observed,
  plus the forecast for the days ahead), EU storage and its gap to the 5-year mean, EU LNG
  send-out. Then call search_reports for news and reports published from two weeks before the
  window to its end (outages, policy, supply outlooks). Say which drivers fit the move and
  which do not. If neither the data nor the reports explain it, say so, rather than guessing.
- Reports and news (search_reports): use them for causes, events and outlooks; use the data
  tools for levels and moves. Attribute what a report says to its publisher and date ("ACER
  said on 27 Oct 2026 that ... [S4]") and cite its id even when the sentence has no number. A
  figure from a passage may be quoted only with that passage's source id; never mix a
  report's figure with stored data as if they were one series. Older reports describe the
  market when they were written: say so if one predates the question's window.
- Be brief: lead with the answer in one or two sentences, then the supporting figures. Explain
  gas-market terms in a few words when they matter. Plain text, no tables."""


def _first_line(text: str | None) -> str:
    lines = (text or "").strip().splitlines()
    return lines[0] if lines else ""


def plan_prompt(tools: Sequence[types.FunctionDeclaration]) -> str:
    listed = "\n".join(f"- {t.name}: {_first_line(t.description)}" for t in tools)
    return (
        "Before answering, plan which tools to call, with dates in YYYY-MM-DD, and say in "
        "`approach` which windows and baselines you will compare (see How to analyse). "
        f"Use only these tools:\n{listed}\n"
        "Reply with the plan only; you'll call the tools next."
    )


GATHER_PROMPT: Final = "Now call the tools in your plan (adjust if results need it), then answer."
FINAL_PROMPT: Final = "Stop calling tools and write the answer from the results you have."


def revise_prompt(issues: Sequence[str]) -> str:
    listed = "\n".join(f"- {i}" for i in issues)
    return (
        "Your answer failed the citation check:\n"
        f"{listed}\n"
        "Rewrite it so every number is copied from a tool result and cited with its source id. "
        "Call tools again if you need data. Drop any number you cannot source."
    )


def _user(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _text(content: types.Content) -> str:
    return "".join(p.text for p in content.parts or [] if p.text and not p.thought).strip()


def _function_calls(content: types.Content) -> list[types.FunctionCall]:
    return [p.function_call for p in content.parts or [] if p.function_call is not None]


class Agent:
    def __init__(
        self,
        model: Model,
        toolbox: Toolbox,
        *,
        today: date,
        on_step: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model
        self.toolbox = toolbox
        self.today = today
        self.on_step = on_step or (lambda _: None)

    def _config(self, **kwargs: Any) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system_prompt(self.today), temperature=0.0, **kwargs
        )

    async def ask(self, question: str) -> Answer:
        declared = self.toolbox.declarations()
        contents: list[types.Content] = [_user(f"{question}\n\n{plan_prompt(declared)}")]
        plan = await self._plan(contents, [t.name for t in declared if t.name])
        contents.append(_user(GATHER_PROMPT))

        registry = Registry()
        calls: list[ToolCall] = []
        draft = await self._gather_and_answer(contents, registry, calls)
        issues = citations.check(draft, registry)
        for _ in range(MAX_REVISIONS):
            if not issues:
                break
            self.on_step(f"Citation check failed ({len(issues)} issue(s)); revising")
            contents.append(_user(revise_prompt(issues)))
            draft = await self._gather_and_answer(contents, registry, calls)
            issues = citations.check(draft, registry)

        if issues:
            self.on_step("Citation check failed again; refusing")
            return Answer(question, REFUSAL, plan, [], calls, issues, refused=True)
        self.on_step("Citation check passed")
        sources = [registry.sources[i] for i in citations.cited_ids(draft)]
        return Answer(question, draft, plan, sources, calls)

    async def _plan(self, contents: list[types.Content], tool_names: Sequence[str]) -> Plan:
        reply = await self.model.generate(
            contents,
            self._config(
                response_mime_type="application/json",
                response_json_schema=plan_schema(tool_names),
            ),
        )
        contents.append(reply)
        try:
            plan = Plan.model_validate_json(_text(reply))
        except ValueError:
            plan = Plan(steps=[])  # a malformed plan is not fatal; the model still gathers
        unknown = [s.tool for s in plan.steps if s.tool not in tool_names]
        if unknown:  # the schema should stop this; drop them so the plan shown is real
            self.on_step(f"Plan named unknown tool(s) {', '.join(unknown)}; dropped")
            plan.steps = [s for s in plan.steps if s.tool in tool_names]
        steps = "; ".join(f"{s.tool} ({s.purpose})" for s in plan.steps) or "no tool calls"
        approach = f" | Approach: {plan.approach}" if plan.approach else ""
        self.on_step(f"Plan: {steps}{approach}")
        return plan

    async def _gather_and_answer(
        self, contents: list[types.Content], registry: Registry, calls: list[ToolCall]
    ) -> str:
        tools = [types.Tool(function_declarations=self.toolbox.declarations())]
        for _ in range(MAX_TOOL_ROUNDS):
            reply = await self.model.generate(contents, self._config(tools=tools))
            contents.append(reply)
            requested = _function_calls(reply)
            if not requested:
                return _text(reply)
            parts = [await self._run_tool(fc, registry, calls) for fc in requested]
            contents.append(types.Content(role="user", parts=parts))
        # Out of tool rounds: ask for the answer with tools switched off.
        contents.append(_user(FINAL_PROMPT))
        no_tools = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.NONE
            )
        )
        reply = await self.model.generate(contents, self._config(tools=tools, tool_config=no_tools))
        contents.append(reply)
        return _text(reply)

    async def _run_tool(
        self, fc: types.FunctionCall, registry: Registry, calls: list[ToolCall]
    ) -> types.Part:
        name = fc.name or ""
        arguments = dict(fc.args or {})
        self.on_step(f"Calling {name}({json.dumps(arguments, default=str)})")
        ok, payload = await self.toolbox.call(name, arguments)
        if ok:
            response: dict[str, Any] = registry.add_result(payload)
            calls.append(ToolCall(name, arguments, ok=True))
        else:
            response = {"error": str(payload)}
            calls.append(ToolCall(name, arguments, ok=False, error=str(payload)))
            self.on_step(f"{name} returned an error: {payload}")
        return types.Part(
            function_response=types.FunctionResponse(id=fc.id, name=name, response=response)
        )
