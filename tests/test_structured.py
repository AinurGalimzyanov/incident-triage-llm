import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from triage import prompts
from triage.evaluate import load_stage2_cases
from triage.fake import DEMO_ANSWERS, DEMO_CASE, ScriptedLLM
from triage.llm import LLMError
from triage.schemas import TriageDecision
from triage.structured import TAMPERS, generate, strict_json_schema, validate
from triage.workflow import run_workflow

TEXTS = {c["id"]: c["text"] for c in load_stage2_cases()}
GOOD = DEMO_ANSWERS["step1"]
TEXT = TEXTS[DEMO_CASE]


# Задание 1: схема

def test_schema_requirements():
    schema = TriageDecision.model_json_schema()
    props = schema["properties"]
    assert len(props) >= 5
    assert schema["additionalProperties"] is False                       # extra="forbid"
    assert "enum" in props["incident_type"]                              # Literal
    assert {"type": "null"} in props["attack_succeeded"]["anyOf"]        # допускает None
    assert props["confidence"]["minimum"] == 0 and props["confidence"]["maximum"] == 1  # Field(ge, le)
    assert props["evidence"]["minItems"] == 1 and props["evidence"]["maxItems"] == 5   # Field(min/max_length)


def test_strict_schema_all_required_no_extra():
    schema = strict_json_schema(TriageDecision)
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    assert "default" not in json.dumps(schema)
    assert "minLength" not in json.dumps(schema)   # перенесено в description, проверяет Pydantic


def test_attack_succeeded_required_but_nullable():
    data = dict(GOOD)
    data.pop("attack_succeeded")
    with pytest.raises(ValidationError):
        TriageDecision.model_validate(data)
    assert TriageDecision.model_validate(dict(GOOD, attack_succeeded=None)).attack_succeeded is None


def test_grounding_only_with_context():
    fake = dict(GOOD, evidence=["этой строки нет в логах"])
    assert TriageDecision.model_validate(fake)                          # без текста не проверить
    with pytest.raises(ValidationError):
        TriageDecision.model_validate(fake, context={"incident_text": TEXT})


# Задание 4: испорченные ответы

INVALID = json.loads(Path("data/invalid_responses.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("item", INVALID, ids=[i["id"] for i in INVALID])
def test_invalid_responses(item):
    check = validate(item["response"], TriageDecision, {"incident_text": TEXTS[item["case_id"]]})
    got = "valid" if check.value is not None else check.kind
    assert got == item["expected"], check.errors


# Задание 3: retry

@pytest.mark.parametrize("name", [n for n in TAMPERS if n.endswith("_once")])
def test_retry_fixes_single_error(name):
    llm = ScriptedLLM([GOOD] * 3)
    res = generate(llm, prompts.TRIAGE, prompts.wrap(TEXT), TriageDecision,
                   context={"incident_text": TEXT}, tamper=TAMPERS[name][0])
    assert res.ok and res.retries == 1
    assert not res.attempts[0].ok and res.attempts[0].tampered
    # вторая попытка ушла с обратной связью: испорченный ответ + список ошибок
    second = llm.requests[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-1]["role"] == "user"
    assert "не прошел проверку" in second[-1]["content"]


def test_retry_exhausted():
    llm = ScriptedLLM([GOOD] * 3)
    res = generate(llm, prompts.TRIAGE, prompts.wrap(TEXT), TriageDecision,
                   context={"incident_text": TEXT}, tamper=TAMPERS["always_bad"][0])
    assert not res.ok and res.value is None
    assert len(res.attempts) == 3                      # 1 попытка + 2 повтора
    assert "не прошел проверку после 3 попыток" in res.error_text()


def test_model_fixes_itself_without_tamper():
    llm = ScriptedLLM(["```json\n{\"incident_type\": \"brute\"}\n```", dict(GOOD, confidence=2), GOOD])
    res = generate(llm, prompts.TRIAGE, prompts.wrap(TEXT), TriageDecision, context={"incident_text": TEXT})
    assert res.ok and res.retries == 2
    assert [a.kind for a in res.attempts] == ["json_syntax", "schema", None]


@pytest.mark.parametrize("reply, kind", [
    (json.dumps([GOOD]), "schema"),
    (json.dumps(dict(GOOD, confidence="0.9")), "schema"),
    (json.dumps(dict(GOOD, confidence=float("nan"))), "json_syntax"),
    (json.dumps(dict(GOOD, evidence=["     "])), "schema"),
])
def test_invalid_shape_and_types(reply, kind):
    check = validate(reply, TriageDecision, {"incident_text": TEXT})
    assert check.value is None and check.kind == kind


def test_api_error_not_retried():
    llm = ScriptedLLM([LLMError("ошибка API: 429"), GOOD])
    res = generate(llm, prompts.TRIAGE, prompts.wrap(TEXT), TriageDecision)
    assert not res.ok and len(res.attempts) == 1 and res.attempts[0].kind == "api"


def test_fallback_to_json_object():
    llm = ScriptedLLM([GOOD], supports_schema=False)
    res = generate(llm, prompts.TRIAGE, prompts.wrap(TEXT), TriageDecision, mode="json_schema")
    assert res.ok and res.mode == "json_object" and res.notes
    assert llm.requests[0]["response_format"] == {"type": "json_object"}
    assert "Других полей не добавляй" in llm.requests[0]["messages"][0]["content"]  # формат ушел в промпт


def test_prompt_mode_has_no_response_format():
    llm = ScriptedLLM([GOOD])
    generate(llm, prompts.TRIAGE, prompts.wrap(TEXT), TriageDecision, mode="prompt")
    assert llm.requests[0]["response_format"] is None
    assert '"evidence" (обязательное)' in llm.requests[0]["messages"][0]["content"]


# Задание 5: интеграция в workflow

def workflow_llm(step1_answers):
    a = DEMO_ANSWERS
    return ScriptedLLM({"step1": step1_answers, "step2a": [a["step2a"]], "step2b": [a["step2b"]],
                        "step3": [a["step3"]]})


def test_workflow_ok():
    run = run_workflow(TEXT, workflow_llm([GOOD]))
    assert run.success and run.llm_calls == 4
    assert run.report.incident_type == "brute_force"


def test_workflow_recovers_after_retry():
    run = run_workflow(TEXT, workflow_llm([GOOD] * 3), tamper="bad_values_once")
    assert run.success and run.llm_calls == 5
    assert [a["ok"] for a in run.steps["1_attempts"]["attempts"]] == [False, True]


def test_workflow_stops_when_retry_exhausted():
    llm = workflow_llm([GOOD] * 3)
    run = run_workflow(TEXT, llm, tamper="always_bad")
    assert not run.success and run.report is None
    assert run.llm_calls == 3                                  # шаги 2а, 2б, 3 не вызывались
    assert all("Определи тип" in r["messages"][0]["content"] for r in llm.requests)


def test_benign_with_low_confidence_goes_full_path():
    text = TEXTS["benign_backup_job"]
    step1 = {"incident_type": "benign", "secondary_type": None, "confidence": 0.55, "attack_succeeded": False,
             "affected_hosts": ["app01"], "evidence": ["upload OK: 4 archives"],
             "reasoning": "Похоже на плановый бэкап, но уверенности нет."}
    run = run_workflow(text, workflow_llm([step1]))
    assert run.success and run.llm_calls == 4
    assert any("полный разбор" in p for p in run.problems)


def test_benign_confident_short_path():
    text = TEXTS["benign_backup_job"]
    step1 = {"incident_type": "benign", "secondary_type": None, "confidence": 0.9, "attack_succeeded": False,
             "affected_hosts": [], "evidence": ["задача nightly_backup в расписании с 2024-03"],
             "reasoning": "Плановый бэкап по расписанию, источник - сервер резервного копирования."}
    run = run_workflow(text, workflow_llm([step1]))
    assert run.success and run.llm_calls == 1 and run.report.severity == "low"