import asyncio
import json

from mcp import stdio_server, types
from mcp.server import Server

from .soc_tools import call_tool, tool_definitions


async def list_tools(_context, _params):
    return types.ListToolsResult(tools=[
        types.Tool(name=tool["name"], description=tool["description"], input_schema=tool["parameters"])
        for tool in tool_definitions()
    ])


async def execute_tool(_context, params):
    result = call_tool(params.name, params.arguments or {})
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
        structured_content=result,
        is_error=not result["ok"],
    )


async def main():
    server = Server("incident-triage", on_list_tools=list_tools, on_call_tool=execute_tool)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())