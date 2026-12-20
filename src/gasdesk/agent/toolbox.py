"""The agent's tools: the GasDesk MCP server, reached through an in-process MCP client.

Going through MCP (rather than importing `mcp_server.tools`) means the agent sees exactly what
any other MCP client sees: the same tool list, JSON schemas, `{data, source}` results and error
messages.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from google.genai import types
from mcp import Client
from mcp.types import TextContent, Tool

from gasdesk.agent.loop import Agent, Answer, Model
from gasdesk.mcp_server.server import Backends, build_server


def declaration(tool: Tool) -> types.FunctionDeclaration:
    """An MCP tool as a Gemini function declaration (Gemini accepts the JSON schema as is)."""
    return types.FunctionDeclaration(
        name=tool.name,
        description=tool.description or "",
        parameters_json_schema=tool.input_schema,
    )


class McpToolbox:
    def __init__(self, client: Client, tools: list[Tool]) -> None:
        self._client = client
        self._tools = tools

    @classmethod
    @asynccontextmanager
    async def open(cls, backends: Backends) -> AsyncIterator[McpToolbox]:
        async with Client(build_server(backends)) as client:
            listed = await client.list_tools()
            yield cls(client, list(listed.tools))

    def declarations(self) -> list[types.FunctionDeclaration]:
        return [declaration(t) for t in self._tools]

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        if name not in {t.name for t in self._tools}:
            return False, f"unknown tool {name!r}; use one of the declared tools"
        result = await self._client.call_tool(name, arguments)
        if result.is_error or result.structured_content is None:
            text = " ".join(c.text for c in result.content if isinstance(c, TextContent))
            return False, text or "the tool failed without a message"
        return True, result.structured_content


async def ask(
    question: str,
    model: Model,
    backends: Backends,
    on_step: Callable[[str], None] | None = None,
) -> Answer:
    """Answer one question with the GasDesk tools."""
    async with McpToolbox.open(backends) as toolbox:
        agent = Agent(model, toolbox, today=backends.today(), on_step=on_step)
        return await agent.ask(question)
