import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from triage.agent import run_agent, run_agent_workflow, run_fixed_workflow
from triage.evaluate import load_stage2_cases
from triage.llm import LLMClient, LLMError
from triage.mcp_client import mcp_backend

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LABELS = {"workflow": "Workflow", "agent": "Агент"}
CATEGORIES = {
    "simple": "простая", "multi": "многошаговая", "temporary": "временный сбой",
    "permanent": "постоянный сбой", "missing": "нет данных", "limit": "лимит",
}


def score(case, result):
    expected = case["expected"]
    calls = result.trace.calls
    sources = [calls[n - 1] for n in result.records]
    correct = (
        result.status == expected["status"]
        and Counter(call["tool"] for call in sources) == Counter(expected["tools"])
        and all(fact.casefold() in result.answer.casefold() for fact in expected["facts"])
    )
    if correct and expected.get("ordered"):
        correct = (
            [call["tool"] for call in sources] == expected["tools"]
            and sources[0]["turn"] < sources[1]["turn"]
        )
    if correct and case["category"] == "temporary":
        correct = any(call["tool"] == case["fault"]["tool"] and call["result"].get("error") == "temporary_error"
                      for call in calls)
    if correct and case["category"] == "permanent":
        denied = [call for call in calls if call["result"].get("error") == "tool_unavailable"]
        correct = (
            len(denied) == 1 and denied[0]["tool"] == case["fault"]["tool"]
            and denied[0]["arguments"] == {"incident_type": case["incident_type"]}
        )
    if correct and case["category"] == "missing":
        correct = any(
            call["tool"] == "get_asset" and call["arguments"] == {"hostname": case["hostname"]}
            and call["result"].get("error") == "not_found" for call in calls
        )
    keys = [(call["tool"], json.dumps(call["arguments"], sort_keys=True)) for call in calls]
    return {
        "solved": correct and expected["status"] in {"complete", "no_data"},
        "correct": correct,
        "llm_calls": result.trace.llm_calls,
        "tool_calls": len(calls),
        "tokens": result.trace.tokens,
        "seconds": result.trace.seconds,
        "repeats": len(keys) - len(set(keys)),
        "unused": sum(call["result"]["ok"] and n not in result.records for n, call in enumerate(calls, 1)),
    }


def summarize(results, mode):
    rows = [item["runs"][mode]["metrics"] for item in results]
    faults = [item["runs"][mode]["metrics"]["correct"] for item in results
              if item["case"]["category"] in {"temporary", "permanent"}]
    totals = {key: mean(row[key] for row in rows) for key in
              ("solved", "correct", "llm_calls", "tool_calls", "tokens", "seconds")}
    totals["faults"] = mean(faults)
    totals["repeats"] = sum(row["repeats"] for row in rows)
    totals["unused"] = sum(row["unused"] for row in rows)
    return totals


def chart(metrics):
    from matplotlib.figure import Figure

    panels = [
        ("solved", "Решённые задачи, %", True), ("correct", "Корректные ответы, %", True),
        ("faults", "Обработка сбоев, %", True), ("tokens", "Токены на задачу", False),
        ("llm_calls", "Запросы к модели", False), ("tool_calls", "Вызовы инструментов", False),
        ("seconds", "Время на задачу, с", False),
        ("unused", "Вызовы вне ответа, всего", False),
    ]
    figure = Figure(figsize=(11, 5.5), layout="constrained")
    axes = list(figure.subplots(2, 4).flat)
    for axis, (key, title, percent) in zip(axes, panels):
        values = [metrics[mode][key] * (100 if percent else 1) for mode in LABELS]
        bars = axis.bar(list(LABELS.values()), values, color=["#407685", "#d18139"], width=0.56)
        axis.set_title(title, fontsize=11)
        axis.set_ylim(0, 112 if percent else max(1, max(values) * 1.24))
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        label = "%.0f" if percent or key in {"tokens", "unused"} else "%.1f"
        axis.bar_label(bars, fmt=label, padding=3, fontsize=10)
    figure.savefig(RESULTS / "Dz4_agents_metrics.png", dpi=150)


def write_report(data):
    results = data["results"]
    metrics = {mode: summarize(results, mode) for mode in LABELS}
    lines = [
        "# ДЗ 4. Агент и фиксированный workflow",
        "",
        f"Оба варианта работали на `{data['model']}` с температурой 0 через один MCP-сервер. "
        "Для сравнения брались готовые поля отчёта. Время классификации и запуска MCP-сервера в замер не входит.",
        "",
        "Критерии записаны в [наборе кейсов](../data/agent_cases.json). Для корректного ответа должны совпасть "
        "итоговый статус, использованные источники и факты. Для поиска по псевдониму важен порядок вызовов.",
        "Запрос про отсутствующую карточку считается решённым, если её отсутствие подтверждено. "
        "При постоянном сбое и лимите корректная остановка засчитывается как правильный ответ, "
        "но запрошенные данные при этом не получены.",
        "Устойчивость считается по трём кейсам со сбоями. Для временного нужен успешный повтор, "
        "для постоянного — сообщение о недоступности после одного отказа.",
        "",
        "| Метрика | Workflow | Агент |",
        "|---|---:|---:|",
    ]
    if data["backend"] == "local":
        lines[3:3] = ["", "Модель работала на локальном OpenAI-совместимом сервере."]
    measures = [
        ("solved", "Решённые задачи", ".0%"), ("correct", "Корректные ответы", ".0%"),
        ("llm_calls", "Обращения к LLM на задачу", ".1f"), ("tool_calls", "Вызовы инструментов на задачу", ".1f"),
        ("tokens", "Токены на задачу", ".0f"), ("seconds", "Среднее время, с", ".2f"),
        ("faults", "Корректная обработка сбоев", ".0%"),
        ("repeats", "Повторные вызовы, всего", "d"), ("unused", "Успешные вызовы, не вошедшие в ответ", "d"),
    ]
    for key, label, fmt in measures:
        cells = " | ".join(format(metrics[mode][key], fmt) for mode in LABELS)
        lines.append(f"| {label} | {cells} |")
    lines.extend([
        "",
        "![Сравнение метрик workflow и агента](Dz4_agents_metrics.png)",
        "",
        "## Отдельные прогоны",
        "",
        "| Кейс | Сценарий | Вариант | Итог | Решён | Корректен | LLM | Инструменты | Токены | Секунды |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|",
    ])
    for item in results:
        case = item["case"]
        for mode, label in LABELS.items():
            row = item["runs"][mode]
            m = row["metrics"]
            solved, correct = ("да" if m[name] else "нет" for name in ("solved", "correct"))
            lines.append(f"| {case['id']} | {CATEGORIES[case['category']]} | {label} | {row['status']} | "
                         f"{solved} | {correct} | {m['llm_calls']} | {m['tool_calls']} | {m['tokens']} | {m['seconds']:.2f} |")
    lines.extend([
        "",
        "[Журнал всех прогонов](Dz4_agents_runs.json) содержит аргументы каждого вызова, ответ инструмента, "
        "выбранные источники и итог агента или workflow. Ошибки, вернувшиеся модели, тоже записаны.",
    ])
    (RESULTS / "Dz4_agents_report.md").write_text("\n".join(lines), encoding="utf-8")
    chart(metrics)


async def compare(llm):
    cases = json.loads((ROOT / "data/agent_cases.json").read_text(encoding="utf-8"))
    results = []
    async with mcp_backend() as (definitions, execute):
        for case in cases:
            row = {"case": case, "runs": {}}
            for mode in LABELS:
                if mode == "agent":
                    result = await run_agent(case, llm, definitions, execute)
                else:
                    result = await run_fixed_workflow(case, llm, execute)
                metrics = score(case, result)
                row["runs"][mode] = {**asdict(result), "metrics": metrics}
                print(f"{mode:8} {case['id']:20} {result.status:14} "
                      f"верно={metrics['correct']} LLM={metrics['llm_calls']} tools={metrics['tool_calls']} "
                      f"{metrics['seconds']:.2f} с", flush=True)
            results.append(row)
    if any(not any(item["runs"][mode]["metrics"]["solved"] for item in results) for mode in LABELS):
        raise RuntimeError("Один из вариантов не решил ни одной задачи. Проверьте подключение к LLM.")
    data = {"model": llm.model, "backend": "openrouter" if llm.openrouter else "local", "results": results}
    (RESULTS / "Dz4_agents_runs.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(data)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-url", help="адрес локального OpenAI-совместимого сервера")
    parser.add_argument("--model", help="имя модели; по умолчанию LLM_MODEL из .env")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compare")
    workflow = commands.add_parser("workflow")
    workflow.add_argument("--case", default="ssh_bruteforce_success")
    args = parser.parse_args()
    mode = "json_object" if args.local_url and args.command == "workflow" else None
    llm = LLMClient(model=args.model, mode=mode, local_url=args.local_url)
    llm.client = llm.client.with_options(max_retries=0, timeout=90 if args.local_url else 30)
    if args.command == "compare":
        RESULTS.mkdir(exist_ok=True)
        await compare(llm)
        return
    cases = {case["id"]: case["text"] for case in load_stage2_cases()}
    if args.case not in cases:
        parser.error(f"Нет кейса {args.case!r}")
    async with mcp_backend() as (definitions, execute):
        run = await run_agent_workflow(cases[args.case], llm, definitions, execute)
    print(run.model_dump_json(indent=2))
    if not run.success or run.steps.get("4_agent", {}).get("status") != "complete":
        sys.exit("Полный прогон не получил всю справку.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main())
    except (LLMError, RuntimeError) as error:
        sys.exit(str(error))