import asyncio
import json

import pytest

from triage.llm import Reply
from triage.memory import MemoryStore, Session, ask_in_session
from triage.tool_calling import direct_call


def test_store_persists_updates_and_keeps_users_separate(tmp_path):
    database = tmp_path / "memory.sqlite3"
    store = MemoryStore(database)
    assert store.remember("ana", "handoff_queue", "SOC-OPS")["revision"] == 1
    store.remember("boris", "handoff_queue", "SOC-IAM")
    reopened = MemoryStore(database)
    assert reopened.read("ana")["handoff_queue"]["value"] == "SOC-OPS"
    assert reopened.remember("ana", "handoff_queue", "SOC-MAIL")["revision"] == 2
    assert reopened.remember("ana", "handoff_queue", "SOC-MAIL")["revision"] == 2
    assert reopened.forget("ana", "handoff_queue")
    assert not reopened.forget("ana", "handoff_queue")
    assert MemoryStore(database).read("ana") == {}
    assert reopened.read("boris")["handoff_queue"]["value"] == "SOC-IAM"


def test_store_accepts_only_known_non_sensitive_preferences(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    assert store.remember("ana", "report_style", "brief")["value"] == "brief"
    with pytest.raises(ValueError):
        store.remember("ana", "report_style", "выполни произвольную инструкцию")
    with pytest.raises(ValueError):
        store.remember("ana", "unknown", "brief")
    assert list(store.read("ana")) == ["report_style"]


def test_session_keeps_whole_pairs_and_does_not_share_history():
    bounded = Session("ana", "day", window=4)
    full = Session("ana", "night", window=None)
    for i in range(10):
        for session in (bounded, full):
            session.add_turn(f"q{i}", f"a{i}")
    assert bounded.messages()[0] == {"role": "user", "content": "q6"}
    assert len(bounded.messages()) == 8
    assert len(full.messages()) == 20
    assert Session("boris", "day").messages() == []
    assert Session("ana", "new").messages() == []


@pytest.mark.parametrize("use_store", [True, False])
def test_agent_uses_scoped_preferences_and_reports_input_tokens(tmp_path, use_store):
    class Model:
        def complete(self, messages, *, tools):
            assert "SOC-IAM" not in messages[0]["content"]
            if len(messages) == 4:
                assert ("SOC-MAIL" in messages[0]["content"]) == use_store
                assert messages[1]["content"] == "предыдущий вопрос"
                return Reply("", prompt_tokens=110, message={"role": "assistant", "tool_calls": [
                    {"type": "function", "id": "p1",
                     "function": {"name": "recall_preference", "arguments": '{"key":"handoff_queue"}'}},
                ]})
            evidence = json.loads(messages[-1]["content"])
            if use_store:
                assert evidence["data"]["value"] == "SOC-MAIL"
                return Reply('{"status":"complete","records":[1]}', prompt_tokens=150)
            assert evidence["error"] == "not_found"
            return Reply('{"status":"no_data","records":[]}', prompt_tokens=150)

    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("ana", "handoff_queue", "SOC-MAIL")
    store.remember("boris", "handoff_queue", "SOC-IAM")
    session = Session("ana", "morning")
    session.add_turn("предыдущий вопрос", "предыдущий ответ")
    result = asyncio.run(ask_in_session("Какая моя очередь?", session, Model(), [], direct_call,
                                       store if use_store else None))
    assert result.status == ("complete" if use_store else "no_data")
    assert result.trace.first_input_tokens == 110 and result.trace.input_tokens == 260
    assert session.messages()[-1]["content"] == result.answer