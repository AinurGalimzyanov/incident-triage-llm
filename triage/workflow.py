import json
import time
from concurrent.futures import ThreadPoolExecutor

from . import prompts
from .llm import LLMError, Usage
from .schemas import IOCs, FinalText, IncidentReport, RunResult, SeverityAssessment, TriageDecision
from .structured import TAMPERS, generate

# для доп. задания этапа 1: ломаем один шаг и смотрим, что будет
FAULTS = {
    "fake_iocs": "шаг 2а добавляет выдуманные IOC",
    "ioc_step_fails": "шаг 2а всегда падает",
    "router_says_benign": "шаг 1 всегда отвечает benign",
}
FAKE_IOCS = IOCs(ips=["185.220.101.99"], domains=["evil-c2.example"], hashes=["deadbeefdeadbeefdeadbeefdeadbeef"])

# этап 2: короткий путь "ложное срабатывание" только при уверенном и непротиворечивом решении шага 1
CLOSE_CONFIDENCE = 0.8


def run_workflow(text, llm, fault=None, mode=None, tamper=None):
    usage = Usage()
    start = time.time()
    problems = []

    def result(**kwargs):
        return RunResult(approach="workflow", seconds=time.time() - start, llm_calls=usage.calls,
                         tokens=usage.total_tokens, problems=problems, **kwargs)

    step1 = generate(
        llm, prompts.TRIAGE, prompts.wrap(text), TriageDecision, usage,
        mode=mode or llm.mode,
        context={"incident_text": text},  # для проверки, что evidence взяты из текста
        tamper=TAMPERS[tamper][0] if tamper else None,
    )
    steps = {"1_attempts": step1.summary()}
    if not step1.ok:
        # невалидный результат дальше не передаем: шаги 2-3 не запускаются
        return result(success=False, error=f"шаг 1: {step1.error_text()}", steps=steps)

    decision = step1.value
    if fault == "router_says_benign":
        decision = decision.model_copy(update={"incident_type": "benign", "secondary_type": None,
                                               "confidence": 1.0, "attack_succeeded": False})
    steps["1_classification"] = decision.model_dump()

    if decision.incident_type == "benign":
        if decision.confidence >= CLOSE_CONFIDENCE and decision.attack_succeeded is False:
            report = IncidentReport(
                incident_type="benign",
                severity="low",
                summary=decision.reasoning,
                recommended_actions=["Закрыть алерт как ложное срабатывание.",
                                     "Проверить, нужно ли исключение в правиле SIEM."],
            )
            return result(success=True, report=report, steps=steps)
        problems.append(f"Шаг 1 считает это ложным срабатыванием, но confidence={decision.confidence}, "
                        f"attack_succeeded={decision.attack_succeeded}: запущен полный разбор")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(extract_iocs, text, llm, usage, problems, fault)
        f2 = pool.submit(assess_severity, text, decision, llm, usage, problems)
        iocs = f1.result()
        assessment = f2.result()

    iocs, removed = iocs.keep_only_found_in(text)
    steps["2a_iocs"] = iocs.model_dump()
    steps["2b_severity"] = assessment.model_dump()

    final = write_report(decision, iocs, assessment, llm, usage, problems)
    steps["3_text"] = final.model_dump()

    report = IncidentReport(
        incident_type=decision.incident_type,
        severity=assessment.severity,
        iocs=iocs,
        mitre_techniques=assessment.mitre_techniques,
        summary=final.summary,
        recommended_actions=final.recommended_actions,
        warnings=list(problems),
    )
    return result(success=True, report=report, removed_iocs=removed, steps=steps)


def extract_iocs(text, llm, usage, problems, fault=None):
    try:
        if fault == "ioc_step_fails":
            raise LLMError("искусственная ошибка")
        iocs = llm.ask_json(prompts.EXTRACT_IOCS, prompts.wrap(text), IOCs, usage)
    except LLMError as e:
        problems.append(f"IOC не извлечены, шаг 2а упал ({e})")
        return IOCs()
    if fault == "fake_iocs":
        iocs = IOCs(**{k: v + getattr(FAKE_IOCS, k) for k, v in iocs.model_dump().items()})
    return iocs


def assess_severity(text, decision, llm, usage, problems):
    try:
        request = prompts.severity_request(text, decision.incident_type, decision.attack_succeeded, decision.evidence)
        return llm.ask_json(prompts.ASSESS_SEVERITY, request, SeverityAssessment, usage)
    except LLMError as e:
        # лучше лишний раз проверить вручную, чем пропустить атаку, поэтому high
        problems.append(f"Критичность не оценена, шаг 2б упал, поставлено high ({e})")
        return SeverityAssessment(severity="high", reasoning="оценка недоступна")


def write_report(decision, iocs, assessment, llm, usage, problems):
    data = {
        "incident_type": decision.incident_type,
        "secondary_type": decision.secondary_type,
        "attack_succeeded": decision.attack_succeeded,
        "affected_hosts": decision.affected_hosts,
        "classification_reasoning": decision.reasoning,
        "iocs": iocs.model_dump(),
        "severity": assessment.severity,
        "mitre_techniques": assessment.mitre_techniques,
        "severity_reasoning": assessment.reasoning,
        "warnings": list(problems),
    }
    try:
        return llm.ask_json(prompts.WRITE_REPORT, json.dumps(data, ensure_ascii=False, indent=2), FinalText, usage)
    except LLMError as e:
        problems.append(f"Шаг 3 упал, текст собран по шаблону ({e})")
        return FinalText(
            summary=f"{decision.reasoning} Критичность: {assessment.severity}.",
            recommended_actions=["Проверить инцидент вручную."],
        )