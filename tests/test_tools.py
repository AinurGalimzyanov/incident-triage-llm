import asyncio
import json

from run_tools import check_errors
from triage.llm import Reply
from triage.mcp_client import mcp_backend
from triage.soc_tools import call_tool, tool_definitions
from triage.tool_calling import MAX_CALLS, ask_with_tools, direct_call


def tool_reply(name, arguments, call_id="call_1"):
    return Reply("", message={"role": "assistant", "tool_calls": [
        {"type": "function", "id": call_id, "function": {"name": name, "arguments": arguments}},
    ]})


def test_tool_results_return_to_model():
    class Model:
        def complete(self, messages, *, tools):
            assert {tool["function"]["name"] for tool in tools} == {
                "get_asset", "find_related_incidents", "get_playbook",
            }
            if len(messages) == 2:
                return tool_reply("get_asset", '{"hostname":"billing-db"}')
            assert messages[-1]["role"] == "tool"
            payload = json.loads(messages[-1]["content"])
            assert payload["ok"]
            if len(messages) == 4:
                assert messages[-1]["tool_call_id"] == "call_1"
                name = payload["data"]["hostname"]
                return tool_reply("find_related_incidents", json.dumps({"hostname": name, "limit": 1}), "call_2")
            assert messages[-1]["tool_call_id"] == "call_2"
            return Reply(payload["data"][0]["id"])

    run = asyncio.run(ask_with_tools("История billing-db", Model(), tool_definitions(), direct_call))
    assert run.error is None and run.answer == "SOC-104"
    assert [call["turn"] for call in run.calls] == [1, 2]


def test_invalid_tool_json_is_returned_as_an_error():
    class Model:
        def complete(self, messages, *, tools):
            if len(messages) == 2:
                return tool_reply("get_asset", "[]")
            assert json.loads(messages[-1]["content"])["error"] == "invalid_arguments"
            return Reply("Неверные аргументы.")

    run = asyncio.run(ask_with_tools("Актив", Model(), tool_definitions(), direct_call))
    assert run.calls[0]["result"]["error"] == "invalid_arguments"


def test_tool_rounds_stop_at_the_limit():
    class Model:
        def complete(self, messages, *, tools):
            return tool_reply("get_asset", '{"hostname":"db02"}', str(len(messages)))

    run = asyncio.run(ask_with_tools("Актив", Model(), tool_definitions(), direct_call))
    assert len(run.calls) == MAX_CALLS and run.llm_calls == MAX_CALLS + 1
    assert "лимит" in run.error


def test_stdio_returns_same_schema_results_and_validation_errors():
    async def verify():
        async with mcp_backend() as (definitions, execute):
            assert definitions == tool_definitions()
            for name, args in [
                ("get_asset", {"hostname": "billing-db"}),
                ("find_related_incidents", {"hostname": "db02", "limit": 2}),
                ("get_playbook", {"incident_type": "phishing"}),
            ]:
                assert await execute(name, args) == call_tool(name, args)
            assert "tool_not_allowed" in await check_errors(execute)

    asyncio.run(verify())