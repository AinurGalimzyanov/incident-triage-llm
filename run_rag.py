import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from statistics import mean
from time import perf_counter
from typing import get_args

from triage.agent import run_agent
from triage.llm import LLMClient, LLMError
from triage.mcp_client import mcp_backend
from triage.rag import (
    DEFAULT_MODE, EMBEDDING_MODEL, K, KNOWLEDGE_TOOL, MODES, ROOT, Scope, answer_question,
    build_index, calibrate, relevant_context, render_context, search_knowledge,
)

RESULTS = ROOT / "results"
LABELS = {"dense": "Baseline", "hybrid": "+ BM25", "filtered": "+ раздел", "hybrid_filtered": "BM25 + раздел"}
KINDS = {"fact": "факты", "paraphrase": "перефразирование", "identifier": "идентификаторы", "multi": "несколько источников"}


def load_json(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def measure_search(index, case, threshold):
    started = perf_counter()
    dense = index.dense_scores(case["question"])
    embedding_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    lexical = index.lexical_scores(case["question"])
    lexical_ms = (perf_counter() - started) * 1000
    for mode in MODES:
        started = perf_counter()
        hits = index.rank(dense, lexical, mode, case.get("scope"))
        chunks = relevant_context(hits, threshold)
        latency = embedding_ms + (perf_counter() - started) * 1000
        if mode.startswith("hybrid"):
            latency += lexical_ms
        yield mode, hits, chunks, latency


def score(case, hits, result):
    expected = set(case["sources"])
    positions = [n for n, hit in enumerate(hits, 1) if hit.chunk.id in expected]
    answer = result["answer"].casefold()
    fact_hits = sum(any(phrase.casefold() in answer for phrase in group) for group in case["facts"])
    if not expected:
        return {"refused": result["status"] == "no_data"}
    citations = set(result["sources"])
    grounded = result["status"] == "answer" and bool(citations) and citations <= expected
    return {
        "hit": bool(positions), "recall": len(positions) / len(expected),
        "mrr": 1 / positions[0] if positions else 0,
        "citation_match": grounded,
        "correct": grounded and fact_hits > 0,
        "complete": grounded and fact_hits == len(case["facts"]) and citations == expected,
        "facts_found": fact_hits,
    }


def comparison_report(data):
    rows = data["results"]
    positive = [row for row in rows if row["case"]["sources"]]
    negative = [row for row in rows if not row["case"]["sources"]]
    lines = [
        "# ДЗ 5. Поиск по регламентам SOC", "",
        f"В базе {data['documents']} документов и {len(data['chunks'])} фрагментов. "
        f"Во всех вариантах использовались `{data['embedding_model']}` и модель ответов `{data['model']}`.",
        f"Тест содержит {len(positive)} вопросов с ответом и {len(negative)} без ответа. "
        f"Порог косинусной близости {data['threshold']:.3f} подобран на отдельном наборе из {len(data['calibration'])} вопросов.",
        "",
        f"Hit Rate, Recall и MRR считаются по первым {K} позициям до применения порога. Время включает "
        "эмбеддинг вопроса и поиск, а в гибриде ещё и BM25. Объём контекста измерен в символах. "
        "При пустом контексте отказ получается без обращения к LLM.",
        "",
        "Ответ считается корректным, если есть хотя бы один ожидаемый факт и ссылки ведут только на "
        "релевантные фрагменты. Для полного ответа нужны все факты и все источники. "
        "Совпадение цитат с разметкой проверяется отдельно от полноты. "
        "Проверка по ключевым фразам может пропустить удачную переформулировку.",
        "",
        "При совпадении вопроса и порядка фрагментов использовался один ответ модели. "
        f"Число вызовов LLM — {data['llm_calls']}.",
        "",
        "| Метрика | " + " | ".join(LABELS.values()) + " |",
        "|---|" + "---:|" * len(MODES),
    ]
    measures = [
        ("Hit Rate@3", "hit", positive, ".0%", "metrics"),
        ("Recall@3", "recall", positive, ".0%", "metrics"),
        ("MRR@3", "mrr", positive, ".3f", "metrics"),
        ("Среднее время поиска, мс", "latency_ms", rows, ".2f", None),
        ("Средний контекст, символов", "context_chars", rows, ".0f", None),
        ("Корректные ответы", "correct", positive, ".0%", "metrics"),
        ("Полные ответы", "complete", positive, ".0%", "metrics"),
        ("Только релевантные ссылки", "citation_match", positive, ".0%", "metrics"),
        ("Верные отказы", "refused", negative, ".0%", "metrics"),
    ]
    for label, key, subset, fmt, container in measures:
        values = []
        for mode in MODES:
            results = [row["modes"][mode] for row in subset]
            avg = mean((result[container] if container else result)[key] for result in results)
            values.append(format(avg, fmt))
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines.extend(["", "## Recall@3 по типам вопросов", "", "| Тип | " + " | ".join(LABELS.values()) + " |",
                  "|---|" + "---:|" * len(MODES)])
    for kind, label in KINDS.items():
        subset = [row for row in positive if row["case"]["kind"] == kind]
        cells = [f"{mean(row['modes'][mode]['metrics']['recall'] for row in subset):.0%}" for mode in MODES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(["", "Порядок фрагментов, ответы и результаты всех проверок есть в "
                      "[журнале эксперимента](Dz5_rag_runs.json)."])
    return "\n".join(lines)


def compare(llm, index, threshold, calibration):
    cases = load_json("rag_cases.json")
    searches = [list(measure_search(index, case, threshold)) for case in cases]
    rows, cache = [], {}
    for case, searches_for_case in zip(cases, searches):
        row = {"case": case, "modes": {}}
        for mode, hits, chunks, latency in searches_for_case:
            key = case["question"], tuple(chunk.id for chunk in chunks)
            if key not in cache:
                cache[key] = answer_question(llm, case["question"], chunks)
            result = cache[key]
            row["modes"][mode] = {
                "ranked": [{"id": hit.chunk.id, "cosine": hit.cosine} for hit in hits],
                "context_ids": list(key[1]), "latency_ms": latency,
                "context_chars": len(render_context(chunks)), "result": result,
                "metrics": score(case, hits, result),
            }
        rows.append(row)
        statuses = ", ".join(f"{mode}={out['result']['status']}" for mode, out in row["modes"].items())
        print(f"{case['id']}: {statuses}", flush=True)
    if not any(result["status"] == "answer" for result in cache.values()):
        raise RuntimeError("Модель не вернула ни одного ответа с источниками.")
    data = {
        "model": llm.model, "embedding_model": EMBEDDING_MODEL, "threshold": threshold,
        "llm_calls": sum(bool(ids) for _, ids in cache), "calibration": calibration,
        "documents": len({chunk.path for chunk in index.chunks}),
        "chunks": [{key: value for key, value in asdict(chunk).items() if key != "text"} for chunk in index.chunks],
        "results": rows,
    }
    (RESULTS / "Dz5_rag_runs.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "Dz5_rag_report.md").write_text(comparison_report(data), encoding="utf-8")


async def agent_demo(llm, index, threshold, question, scope):
    async with mcp_backend() as (definitions, mcp_call):
        async def execute(name, arguments):
            if name == KNOWLEDGE_TOOL["name"]:
                return await asyncio.to_thread(search_knowledge, index, threshold, arguments)
            return await mcp_call(name, arguments)

        request = {"question": f"Найди ответ в базе знаний SOC. {question}"}
        if scope:
            request["question"] += f" Пользователь выбрал раздел {scope}."
        result = await run_agent(request, llm, [*definitions, KNOWLEDGE_TOOL], execute)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    if not any(result.trace.calls[n - 1]["tool"] == "search_knowledge" for n in result.records):
        sys.exit("Агент не сослался на найденные фрагменты.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-url", help="адрес локального OpenAI-совместимого сервера")
    parser.add_argument("--model")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compare")
    for name in ("ask", "agent"):
        command = commands.add_parser(name)
        command.add_argument("question")
        command.add_argument("--scope", choices=get_args(Scope))
        if name == "ask":
            command.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    llm = LLMClient(model=args.model, local_url=args.local_url)
    llm.client = llm.client.with_options(max_retries=0, timeout=90 if args.local_url else 30)
    index = build_index()
    examples = load_json("rag_calibration.json")
    threshold, scores = calibrate(index, examples)
    if args.command == "compare":
        calibration = [{**case, "cosine": score} for case, score in zip(examples, scores)]
        compare(llm, index, threshold, calibration)
    elif args.command == "agent":
        asyncio.run(agent_demo(llm, index, threshold, args.question, args.scope))
    else:
        mode = args.mode or ("filtered" if args.scope else DEFAULT_MODE)
        hits = index.rank(index.dense_scores(args.question), index.lexical_scores(args.question), mode, args.scope)
        chunks = relevant_context(hits, threshold)
        result = answer_question(llm, args.question, chunks)
        print(json.dumps({**result, "documents": {chunk.id: chunk.path for chunk in chunks}},
                         ensure_ascii=False, indent=2))
        if result["status"] in {"api_error", "invalid"}:
            sys.exit("Модель не вернула проверяемый ответ.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        main()
    except (LLMError, RuntimeError) as error:
        sys.exit(str(error))