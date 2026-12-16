import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import Client, MCPError, StdioServerParameters

from .soc_tools import TOOLS, tool_error


@asynccontextmanager
async def mcp_backend():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "triage.mcp_server"],
        cwd=Path(__file__).resolve().parents[1],
    )
    async with Client(params, read_timeout_seconds=10) as client:
        listed = await client.list_tools()
        definitions = [
            {"name": tool.name, "description": tool.description, "parameters": tool.input_schema}
            for tool in listed.tools if tool.name in TOOLS
        ]
        if {tool["name"] for tool in definitions} != set(TOOLS):
            raise RuntimeError("MCP-сервер вернул неполный список инструментов.")

        async def execute(name, arguments):
            if name not in TOOLS:
                return tool_error("tool_not_allowed", "Инструмент отсутствует в списке разрешённых.")
            try:
                result = await client.call_tool(name, arguments)
            except (MCPError, TimeoutError, OSError):
                return tool_error("mcp_error", "MCP-сервер не выполнил запрос.")
            payload = result.structured_content
            if payload is None or payload.get("ok") != (not result.is_error):
                return tool_error("mcp_error", "MCP-сервер вернул некорректный результат.")
            return payload

        yield definitions, execute