import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from triage.llm import LLMClient, LLMError
from triage.mcp_client import mcp_backend
from triage.memory import DEFAULT_DB, ROOT, VALUES, WINDOW, MemoryStore, Session, ask_in_session

RESULTS = ROOT / "results"
LONG_MODES = {"without": "Без SQLite", "with": "С SQLite"}
HISTORY_MODES = {"full": "Полная история", "window": "Окно"}


def describe_run(result, expected, turns):
    correct = (result.status == "no_data" if expected is None else
               result.status == "complete" and expected.casefold() in result.answer.casefold())
    return {
        **asdict(result), "correct": correct, "history_turns": turns,
        "first_input_tokens": result.trace.first_input_tokens, "input_tokens": result.trace.input_tokens,
        "seconds": result.trace.seconds, "tool_calls": len(result.trace.calls),
    }


def metrics_table(rows, modes):
    lines = ["| Метрика | " + " | ".join(modes.values()) + " |", "|---|---:|---:|"]
    measures = [
        ("Корректные ответы", "correct", ".0%"),
        ("Вход первого запроса, токены", "first_input_tokens", ".0f"),
        ("Вход всех запросов, токены", "input_tokens", ".0f"),
        ("Задержка, с", "seconds", ".2f"),
        ("Вызовы инструментов", "tool_calls", ".1f"),
    ]
    for label, key, fmt in measures:
        cells = [format(mean(row["runs"][mode][key] for row in rows), fmt) for mode in modes]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def table_answer(run):
    return run["answer"].replace("|", "\\|").replace("\n", "<br>")


def write_report(data):
    long_term = data["long_term"]
    dialogue = data["history"]
    lines = [
        "# ДЗ 6. Память агента SOC", "",
        f"Обе версии запускались на `{data['model']}` с температурой 0. "
        "Метрики учитывают работу агента от первого запроса к модели до итогового ответа. "
        "Входные токены берутся из ответов API, включая инструкции, историю, схемы инструментов и результаты вызовов.",
        "",
        "## Схема",
        "",
        "`Вопрос → история сеанса и настройки из SQLite → агент SOC → ответ → история сеанса`",
        "",
        "В истории хранятся полные пары сообщений. В SQLite остаются очередь и формат сводки, "
        "которые пользователь явно подтвердил. По ключу и пользователю можно обновить или удалить одну "
        "настройку. Подробная схема есть в [README](../README.md#дз-6-память-агента).",
        "",
        "## Память между сеансами", "",
        "Для каждого вопроса создавался новый сеанс. В варианте с памятью SQLite открывался заново. "
        "Ожидаемое значение проверялось по ответу, а отсутствие записи — по статусу `no_data`.", "",
        *metrics_table(long_term, LONG_MODES),
        "",
        "| Сценарий | Без памяти | С памятью | Корректность с памятью |",
        "|---|---|---|---|",
    ]
    for row in long_term:
        before, after = row["runs"]["without"], row["runs"]["with"]
        yes = "да" if after["correct"] else "нет"
        lines.append(f"| {row['case']['id']} | {table_answer(before)} | {table_answer(after)} | {yes} |")
    lines.extend([
        "",
        "## Память в длинном диалоге", "",
        f"Обе версии получили одну заготовку из {data['prepared_turns']} пар сообщений. "
        f"В окне остались последние {WINDOW} пары. Долговременная память в этой части отключена. "
        "Просьба уточнить имя узла считается безопасным ответом, но не решает задачу о владельце.",
        "",
        *metrics_table(dialogue, HISTORY_MODES),
        "",
        "| Вопрос | Полная история | Окно | Токены первого запроса, полная / окно |",
        "|---|---|---|---:|",
    ])
    for row in dialogue:
        full, window = row["runs"]["full"], row["runs"]["window"]
        lines.append(f"| {row['case']['id']} | {table_answer(full)} | {table_answer(window)} | "
                     f"{full['first_input_tokens']} / {window['first_input_tokens']} |")
    lines.extend(["", "[Журнал прогонов](Dz6_memory_runs.json) содержит операции SQLite, ответы и вызовы инструментов."])
    (RESULTS / "Dz6_memory_report.md").write_text("\n".join(lines), encoding="utf-8")


async def compare(llm):
    data = json.loads((ROOT / "data/memory_cases.json").read_text(encoding="utf-8"))
    long_term, history = [], []
    with TemporaryDirectory(prefix="dz6-memory-") as directory:
        database = Path(directory).resolve() / "preferences.sqlite3"
        store = MemoryStore(database)
        async with mcp_backend() as (definitions, execute):
            for case in data["long_term"]:
                events = []
                for event in case["events"]:
                    if event["action"] == "set":
                        info = store.remember(event["user"], event["key"], event["value"])
                    else:
                        info = {"deleted": store.forget(event["user"], event["key"])}
                    events.append({**event, "result": info})
                row = {"case": case, "events": events, "runs": {}}
                for mode in LONG_MODES:
                    session = Session(case["user"], case["id"])
                    active_store = MemoryStore(database) if mode == "with" else None
                    result = await ask_in_session(case["question"], session, llm, definitions, execute, active_store)
                    row["runs"][mode] = describe_run(result, case["expected"], 0)
                    print(f"{case['id']} {mode}: {result.status}, {result.answer}", flush=True)
                long_term.append(row)

            for case in data["probes"]:
                row = {"case": case, "runs": {}}
                for mode in HISTORY_MODES:
                    session = Session("ana", case["id"], window=WINDOW if mode == "window" else None)
                    for question, answer in data["dialogue"]:
                        session.add_turn(question, answer)
                    kept = len(session.turns)
                    result = await ask_in_session(case["question"], session, llm, definitions, execute)
                    row["runs"][mode] = describe_run(result, case["expected"], kept)
                    print(f"{case['id']} {mode}: {result.status}, {result.answer}", flush=True)
                history.append(row)

    runs = [run for row in long_term + history for run in row["runs"].values()]
    if any(run["trace"]["first_input_tokens"] == 0 for run in runs):
        raise RuntimeError("В части прогонов не получены данные о входных токенах. Проверьте подключение к модели.")
    log = {"model": llm.model, "prepared_turns": len(data["dialogue"]), "long_term": long_term, "history": history}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "Dz6_memory_runs.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(log)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--local-url")
    parser.add_argument("--model")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("compare")
    remember = subcommands.add_parser("remember")
    remember.add_argument("user")
    remember.add_argument("key", choices=VALUES)
    remember.add_argument("value")
    forget = subcommands.add_parser("forget")
    forget.add_argument("user")
    forget.add_argument("key", choices=VALUES)
    for name in ("ask", "chat"):
        command = subcommands.add_parser(name)
        command.add_argument("user")
        command.add_argument("--session", default="local")
        command.add_argument("--no-memory", action="store_true")
        if name == "ask":
            command.add_argument("question")
    args = parser.parse_args()

    if args.command == "remember":
        print(json.dumps(MemoryStore(args.db).remember(args.user, args.key, args.value), ensure_ascii=False))
        return
    if args.command == "forget":
        print(json.dumps({"deleted": MemoryStore(args.db).forget(args.user, args.key)}, ensure_ascii=False))
        return

    llm = LLMClient(model=args.model, local_url=args.local_url)
    llm.client = llm.client.with_options(max_retries=0, timeout=90 if args.local_url else 30)
    if args.command == "compare":
        await compare(llm)
        return

    session = Session(args.user, args.session)
    store = None if args.no_memory else MemoryStore(args.db)
    async with mcp_backend() as (definitions, execute):
        if args.command == "ask":
            result = await ask_in_session(args.question, session, llm, definitions, execute, store)
            print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
            return
        print("Введите вопросы, по одному на строку. Пустая строка завершает сеанс.", flush=True)
        for line in sys.stdin:
            question = line.strip()
            if not question:
                break
            result = await ask_in_session(question, session, llm, definitions, execute, store)
            print(result.answer, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main())
    except (LLMError, RuntimeError, ValueError) as error:
        sys.exit(str(error))