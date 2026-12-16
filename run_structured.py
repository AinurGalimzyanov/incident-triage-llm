import argparse
import json
import sys
from pathlib import Path

from triage import prompts
from triage.evaluate import load_stage2_cases, score_structured, structured_table, summarize_structured
from triage.fake import DEMO_ANSWERS, DEMO_CASE, ScriptedLLM
from triage.llm import LLMClient, LLMError
from triage.schemas import TriageDecision
from triage.structured import MAX_RETRIES, generate
from triage.workflow import run_workflow

MODES = {"prompt": "Prompt-only", "json_schema": "JSON Schema"}
SCENARIOS = {
    "Обычный ответ": None,
    "Одна ошибка": "bad_values_once",
    "Ошибки на всех попытках": "always_bad",
}


def save(output_dir, name, content):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / name).write_text(content + "\n", encoding="utf-8")


def compare_case(llm, case, mode):
    text = case["text"]
    result = generate(llm, prompts.TRIAGE, prompts.wrap(text), TriageDecision,
                      mode=mode, context={"incident_text": text})
    row = score_structured(result, case)
    row["errors"] = [
        {"attempt": a.number, "kind": a.kind, "details": a.errors}
        for a in result.attempts if a.kind
    ]
    verdict = "OK" if result.ok else result.error_text()
    print(f"{mode:11} {case['id']}: {verdict} (повторов: {result.retries})", flush=True)
    return row, result.notes


def compare(llm, cases):
    rows = {mode: [] for mode in MODES}
    notes = set()
    for case in cases:
        for mode in MODES:
            row, case_notes = compare_case(llm, case, mode)
            rows[mode].append(row)
            notes.update(case_notes)
    return comparison_report(llm.model, cases, rows, notes), rows


def comparison_report(model, cases, rows, notes=()):
    names = {
        mode: "JSON mode" if {r["mode"] for r in rows[mode]} == {"json_object"} else label
        for mode, label in MODES.items()
    }
    metrics = {names[mode]: summarize_structured(results) for mode, results in rows.items()}
    lines = [
        "# Сравнение режимов",
        "",
        f"Модель `{model}`, {len(cases)} кейсов, температура 0, до {MAX_RETRIES} повторов.",
        "Время и токены на кейс включают повторы. Проценты считаются от всех кейсов.",
    ]
    if notes:
        lines.extend(["", *sorted(notes)])
    lines.extend(["", structured_table(metrics), "", "## Ошибки по кейсам", ""])
    for mode, results in rows.items():
        for row, case in zip(results, cases):
            prefix = f"- {names[mode]}, `{row['case']}`"
            for error in row["errors"]:
                details = ", ".join(error["details"]).replace("\n", " ")
                lines.append(f"{prefix}, попытка {error['attempt']} ({error['kind']}) — {details}")
            if row["valid_final"] and (not row["type_ok"] or not row["succeeded_ok"]):
                expected = case["expected"]
                lines.append(f"{prefix} прошёл Pydantic. Тип {row['type']}, эталон {expected['incident_type']}. "
                             f"attack_succeeded={row['attack_succeeded']}, эталон {expected['attack_succeeded']}.")
    if lines[-1] == "":
        lines.append("Все ответы прошли проверку и совпали с разметкой.")
    return "\n".join(lines)


def workflow_demo(llm=None):
    text = next(case["text"] for case in load_stage2_cases() if case["id"] == DEMO_CASE)
    lines = ["# Проверка workflow", "", f"Кейс `{DEMO_CASE}`. Модель — {llm.model if llm else 'подставная'}.", ""]
    runs = []
    for title, tamper in SCENARIOS.items():
        if llm is None:
            answers = {step: [answer] for step, answer in DEMO_ANSWERS.items()}
            answers["step1"] *= 3
            model = ScriptedLLM(answers)
        else:
            model = llm
        run = run_workflow(text, model, tamper=tamper)
        runs.append(run)
        step1 = run.steps["1_attempts"]
        attempts = ", ".join(a["kind"] or "OK" for a in step1["attempts"])
        steps = ", ".join(key for key in run.steps if key != "1_attempts") or "разбор остановлен"
        lines.extend([f"## {title}", "", f"- Попытки шага 1 — {attempts}",
                      f"- Выполненные шаги — {steps}", f"- Успех — {run.success}, LLM-вызовов — {run.llm_calls}"])
        if step1["notes"]:
            lines.append("- " + " ".join(step1["notes"]))
        if run.error:
            lines.append(f"- Ошибка — {run.error}")
        lines.append("")
    return "\n".join(lines), runs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema")
    commands.add_parser("compare").add_argument("--limit", type=int)
    commands.add_parser("workflow-demo").add_argument("--offline", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir

    if args.command == "schema":
        schema = TriageDecision.model_json_schema()
        save(output_dir, "triage_decision_schema.json", json.dumps(schema, ensure_ascii=False, indent=2))
        return
    try:
        if args.command == "workflow-demo":
            report, runs = workflow_demo(None if args.offline else LLMClient())
            print(report)
            if [r.success for r in runs] != [True, True, False] or runs[-1].steps["1_attempts"]["retries"] != 2:
                sys.exit("Демонстрация не прошла")
            if not args.offline:
                save(output_dir, "workflow_demo.md", report.rstrip())
            return

        cases = load_stage2_cases()
        if args.limit is not None and not 1 <= args.limit <= len(cases):
            parser.error(f"--limit должен быть от 1 до {len(cases)}")
        llm = LLMClient()
        report, rows = compare(llm, cases[:args.limit])
        if any(all(r["kinds"] == ["api"] for r in mode_rows) for mode_rows in rows.values()):
            sys.exit("Один из режимов не получил ни одного ответа от API")
        data = {"model": llm.model, "rows": rows}
        save(output_dir, "structured_compare.md", report)
        save(output_dir, "structured_compare.json", json.dumps(data, ensure_ascii=False, indent=2))
        print(report)
    except LLMError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()