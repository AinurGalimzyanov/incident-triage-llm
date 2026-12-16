import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from triage.evaluate import load_stage2_cases
from triage.llm import LLMClient, LLMError
from triage.mcp_client import mcp_backend
from triage.soc_tools import tool_definitions
from triage.tool_calling import ask_with_tools, direct_call, run_enriched_workflow

ROOT = Path(__file__).resolve().parent
NEGATIVE_CASES = [
    ("Необъявленный инструмент", "read_file", {"path": ".env"}, "tool_not_allowed"),
    ("Путь вместо имени узла", "get_asset", {"hostname": "../.env"}, "invalid_arguments"),
    ("Запрошено слишком много записей", "find_related_incidents",
     {"hostname": "db02", "limit": 999}, "invalid_arguments"),
    ("Отсутствующий актив", "get_asset", {"hostname": "missing01"}, "not_found"),
]


def calls_match(case, calls):
    def key(call):
        return call["tool"], json.dumps(call["arguments"], sort_keys=True)

    if Counter(map(key, calls)) != Counter(map(key, case["calls"])):
        return False
    if case.get("sequential"):
        expected = [key(call) for call in case["calls"]]
        return list(map(key, calls)) == expected and calls[0]["turn"] < calls[1]["turn"]
    return True


def errors_report(results):
    lines = ["## Проверка ошибок", "", "| Сценарий | A: Python | B: MCP |", "|---|---|---|"]
    for label, results_by_mode in results:
        lines.append(f"| {label} | {results_by_mode[0]} | {results_by_mode[1]} |")
    return "\n".join(lines)


async def check_errors(mcp_call):
    rows = []
    for label, tool, args, expected in NEGATIVE_CASES:
        results = [await call(tool, args) for call in (direct_call, mcp_call)]
        if any(result.get("ok") or result.get("error") != expected for result in results):
            raise RuntimeError(f"Некорректное поведение: {label}.")
        rows.append((label, [result["error"] for result in results]))
    return errors_report(rows)


async def compare(llm):
    cases = json.loads((ROOT / "data/tool_cases.json").read_text(encoding="utf-8"))
    started = perf_counter()
    async with mcp_backend() as (mcp_tools, mcp_call):
        startup = perf_counter() - started
        backends = {"A": (tool_definitions(), direct_call), "B": (mcp_tools, mcp_call)}
        lines = [
            "# ДЗ 3. Python-функции и MCP",
            "",
            f"Для обоих вариантов использовались `{llm.model}` с температурой 0, те же пять запросов и те же схемы.",
            f"Запуск MCP-сервера и получение списка инструментов заняли {startup:.3f} с. Это время замерялось отдельно.",
            "",
            "Время в таблице включает запросы к модели и работу инструментов.",
            "В столбце «Выбор и аргументы» отмечено точное совпадение с ожидаемыми вызовами. При поиске "
            "по псевдониму история должна запрашиваться в отдельном раунде после получения имени узла.",
            "Задача засчитывается, если инструменты вернули данные и модель указала ожидаемые факты в ответе.",
            "",
            "| Запрос | Вариант | Выбор и аргументы | Задача выполнена | Вызовы | Время, с | Ошибки |",
            "|---|---|---|---|---:|---:|---|",
        ]
        examples = ["## Ответы модели и вызовы", ""]
        stats = {"A": [], "B": []}
        for case in cases:
            for mode, (definitions, execute) in backends.items():
                run = await ask_with_tools(case["question"], llm, definitions, execute)
                chosen = calls_match(case, run.calls)
                failures = [call["result"]["error"] for call in run.calls if not call["result"]["ok"]]
                if run.error:
                    failures.append(run.error)
                passed = bool(run.calls) and not failures and all(
                    fact.casefold() in run.answer.casefold() for fact in case["facts"]
                )
                stats[mode].append((chosen, passed, run.seconds))
                lines.append(
                    f"| {case['id']} | {mode} | {'да' if chosen else 'нет'} | {'да' if passed else 'нет'} | "
                    f"{len(run.calls)} | {run.seconds:.2f} | {', '.join(failures) or '—'} |"
                )
                print(f"{mode} {case['id']}: выбор={chosen}, задача={passed}, "
                      f"вызовов={len(run.calls)}, {run.seconds:.2f} с", flush=True)
                examples.extend([f"### {case['id']} ({mode})", ""])
                for call in run.calls:
                    args = json.dumps(call["arguments"], ensure_ascii=False)
                    examples.append(f"- Раунд {call['turn']}, `{call['tool']}({args})`.")
                examples.extend(["", run.answer or run.error, ""])
        if not any(row[1] for row in stats["A"]) or not any(row[1] for row in stats["B"]):
            raise RuntimeError("Один из вариантов не выполнил ни одной тестовой задачи.")
        lines.extend(["", await check_errors(mcp_call), "", *examples, "## Выводы", ""])
        for mode, rows in stats.items():
            lines.append(f"- {mode}: верных наборов вызовов {sum(row[0] for row in rows)}/{len(rows)}, "
                         f"задач выполнено {sum(row[1] for row in rows)}/{len(rows)}, "
                         f"среднее время {sum(row[2] for row in rows) / len(rows):.2f} с.")
        lines.extend([
            "",
            "Прямые вызовы проще подключить внутри одного Python-проекта. MCP позволяет использовать "
            "этот же справочник из другого клиента. В приложении при этом нужно запустить сервер и "
            "учесть ошибки связи с ним.",
            "",
            "Время включает ожидание OpenRouter. Для оценки задержки самого MCP нужны отдельные "
            "замеры вызовов инструментов без модели.",
        ])

    path = ROOT / "results/tools_report.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт сохранён в {path.relative_to(ROOT)}")


async def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compare")
    commands.add_parser("errors")
    workflow = commands.add_parser("workflow")
    workflow.add_argument("--case", default="ssh_bruteforce_success")
    args = parser.parse_args()

    if args.command == "compare":
        await compare(LLMClient())
        return
    if args.command == "errors":
        async with mcp_backend() as (_, execute):
            print(await check_errors(execute))
        return
    cases = {case["id"]: case["text"] for case in load_stage2_cases()}
    if args.case not in cases:
        parser.error(f"Нет кейса {args.case!r}. Доступны: {', '.join(cases)}")
    async with mcp_backend() as (definitions, execute):
        result = await run_enriched_workflow(cases[args.case], LLMClient(), definitions, execute)
    print(result.model_dump_json(indent=2))
    context = result.steps.get("4_soc_context", {})
    if not result.success or context.get("error") or not any(
        call["result"]["ok"] for call in context.get("calls", [])
    ):
        sys.exit("Полный прогон не получил справку из инструментов.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main())
    except (LLMError, RuntimeError) as error:
        sys.exit(str(error))