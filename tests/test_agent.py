import asyncio
import json

import pytest

from triage.agent import finish, run_agent, run_agent_workflow, run_fixed_workflow
from triage.evaluate import load_cases
from triage.fake import DEMO_ANSWERS, DEMO_CASE, ScriptedLLM
from triage.llm import Reply
from triage.soc_tools import tool_definitions
from triage.tool_calling import ToolRun, direct_call


def tool_call(name, args):
    return Reply("", message={"role": "assistant", "tool_calls": [
        {"type": "function", "id": f"call_{name}", "function": {"name": name, "arguments": json.dumps(args)}},
    ]})


def test_agent_can_retry_and_reference_successful_result():
    class Model:
        def complete(self, messages, *, tools):
            name, args = "get_asset", {"hostname": "db02"}
            if len(messages) == 2:
                return tool_call(name, args)
            result = json.loads(messages[-1]["content"])
            if result["record"] == 1:
                assert result["error"] == "temporary_error"
                return tool_call(name, args)
            assert result["record"] == 2 and result["ok"]
            return Reply('{"status":"complete","records":[2]}')

    case = {"question": "Кто владелец db02?", "fault": {"kind": "temporary", "tool": "get_asset"}}
    result = asyncio.run(run_agent(case, Model(), tool_definitions(), direct_call))
    assert result.status == "complete" and "Payments SRE" in result.answer
    assert result.records == [2] and result.trace.llm_calls == 3


def test_agent_rejects_references_to_missing_or_failed_results():
    for record in (1, 2):
        run = ToolRun(answer=f'{{"status":"complete","records":[{record}]}}',
                      calls=[{"tool": "get_playbook", "result": {"ok": False, "error": "tool_unavailable"}}])
        result = finish(run)
        assert result.status == "invalid_answer" and result.records == []


def test_agent_stops_before_executing_a_call_over_budget():
    class Model:
        def complete(self, messages, *, tools):
            return tool_call("get_asset", {"hostname": "db02"})

    result = asyncio.run(run_agent({"question": "Узел db02", "max_calls": 1},
                                   Model(), tool_definitions(), direct_call))
    assert result.status == "limit"
    assert len(result.trace.calls) == 1 and result.trace.llm_calls == 2


def test_fixed_workflow_resolves_alias_before_history():
    class Model:
        def complete(self, messages, response_format):
            assert response_format["type"] == "json_object"
            return Reply('{"status":"complete","records":[1,2]}')

    case = {"question": "Узел и история", "hostname": "billing-db", "history_limit": 2}
    result = asyncio.run(run_fixed_workflow(case, Model(), direct_call))
    assert result.status == "complete"
    assert result.trace.calls[1]["arguments"] == {"hostname": "db02", "limit": 2}
    assert "SOC-104" in result.answer and "SOC-092" in result.answer


@pytest.mark.parametrize(("records", "status"), [([1, 2, 3], "complete"), ([1, 3], "partial")])
def test_full_workflow_checks_agent_coverage(records, status):
    class Model(ScriptedLLM):
        def complete(self, messages, response_format=None, *, tools=None):
            if tools is None:
                return super().complete(messages, response_format)
            if len(messages) == 2:
                assert "db02" in messages[-1]["content"] and "brute_force" in messages[-1]["content"]
                calls = [
                    ("get_asset", {"hostname": "db02"}),
                    ("find_related_incidents", {"hostname": "db02", "limit": 1}),
                    ("get_playbook", {"incident_type": "brute_force"}),
                ]
                return Reply("", message={"role": "assistant", "tool_calls": [
                    tool_call(name, args).message["tool_calls"][0] for name, args in calls
                ]})
            return Reply(json.dumps({"status": "complete", "records": records}))

    text = next(case["text"] for case in load_cases() if case["id"] == DEMO_CASE)
    llm = Model({step: [answer] for step, answer in DEMO_ANSWERS.items()})
    run = asyncio.run(run_agent_workflow(text, llm, tool_definitions(), direct_call))
    assert run.success and run.report.incident_type == "brute_force"
    context = run.steps["4_agent"]
    assert context["status"] == status and "PB-01" in context["answer"]