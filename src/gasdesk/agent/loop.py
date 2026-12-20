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
    tool: str = Field(description="Tool to call, e.g. get_storage.")
    purpose: str = Field(description="What this call is for, in a few words.")


class Plan(BaseModel):
    steps: list[PlanStep] = Field(description="Tool calls in order. Empty if no data is needed.")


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
  the id of the source it came from, e.g. "EU storage was 71.2% full on 18 Dec 2026 [S1]."
  Use the ids given in each result's `source` list; cite several like [S1, S2].
- Quote numbers as the data gives them (rounding is fine). The only number you may work out is
  the change in one field between two dates, cited to the same source.
- If a tool says the data is not stored, say that the data is not available, with no estimate.
  Never use numbers from memory. If no tool covers the question, say so: for example there is
  no forward curve or seasonal spread data yet, only the TTF front month.
- Units: energy in TWh, prices in EUR/MWh (Henry Hub also USD/MMBtu), temperatures in C. Storage,
  LNG and flow dates are gas days (06:00 to 06:00 CET).
- Be brief: lead with the answer in one or two sentences, then the supporting figures. Explain
  gas-market terms in a few words when they matter. Plain text, no tables."""


PLAN_PROMPT: Final = (
    "Before answering, plan which tools to call, with dates in YYYY-MM-DD. "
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
        contents: list[types.Content] = [_user(f"{question}\n\n{PLAN_PROMPT}")]
        plan = await self._plan(contents)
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

    async def _plan(self, contents: list[types.Content]) -> Plan:
        reply = await self.model.generate(
            contents,
            self._config(
                response_mime_type="application/json",
                response_json_schema=Plan.model_json_schema(),
            ),
        )
        contents.append(reply)
        try:
            plan = Plan.model_validate_json(_text(reply))
        except ValueError:
            plan = Plan(steps=[])  # a malformed plan is not fatal; the model still gathers
        steps = "; ".join(f"{s.tool} ({s.purpose})" for s in plan.steps) or "no tool calls"
        self.on_step(f"Plan: {steps}")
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
