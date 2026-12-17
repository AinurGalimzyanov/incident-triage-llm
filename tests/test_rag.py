import json

from triage.agent import finish
from triage.llm import Reply
from triage.rag import Chunk, Hit, ROOT, RagIndex, answer_question, load_chunks, relevant_context
from triage.tool_calling import ToolRun


def test_annotated_sources_exist_and_calibration_is_separate():
    chunks = load_chunks()
    ids = {chunk.id for chunk in chunks}
    cases = json.loads((ROOT / "data/rag_cases.json").read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / "data/rag_calibration.json").read_text(encoding="utf-8"))
    assert chunks and len(cases) >= 15
    assert all(set(case["sources"]) <= ids for case in cases)
    assert {case["question"] for case in cases}.isdisjoint(case["question"] for case in calibration)
    assert all((ROOT / chunk.path).is_file() for chunk in chunks)


def test_hybrid_supports_exact_code_and_filter_limits_candidates():
    class Embedder:
        def embed(self, texts):
            return [[0, 1] if "EDR-17" in text else [1, 0] for text in texts]

    chunks = [
        Chunk("other", "other.md", "Метки", "web", "one", "Прочая карточка"),
        Chunk("target", "target.md", "Телеметрия", "endpoint", "one", "Пакет EDR-17"),
    ]
    index = RagIndex(chunks, Embedder())
    dense = index.dense_scores("EDR")
    lexical = index.lexical_scores("EDR-17")
    assert index.rank(dense, lexical, "dense")[0].chunk.id == "other"
    assert index.rank(dense, lexical, "hybrid")[0].chunk.id == "target"
    assert [hit.chunk.id for hit in index.rank(dense, lexical, "filtered", "endpoint")] == ["target"]
    assert relevant_context(index.rank(dense, lexical, "filtered", "endpoint"), 0.5) == []


def test_model_cannot_quote_a_source_outside_context_and_empty_context_skips_llm():
    class Model:
        calls = 0

        def complete(self, messages, response_format, *, max_tokens):
            self.calls += 1
            return Reply('{"answer":"Запись найдена","sources":["invented"]}')

    llm = Model()
    chunk = load_chunks()[0]
    answer = answer_question(llm, "Вопрос о справочнике", relevant_context([Hit(chunk, 0.7)], 0.5))
    assert answer["status"] == "invalid" and answer["sources"] == []
    assert answer_question(llm, "Другой вопрос", [])["reason"] == "threshold"
    assert llm.calls == 1


def test_agent_renders_rag_sources_from_tool_results():
    run = ToolRun(answer='{"status":"complete","records":[1]}', calls=[
        {"tool": "search_knowledge", "result": {"ok": True, "data": [
            {"id": "waf#correlation", "text": "Ключ сопоставления — request-id."},
        ]}},
    ])
    result = finish(run)
    assert result.status == "complete"
    assert result.answer == "[waf#correlation] Ключ сопоставления — request-id."