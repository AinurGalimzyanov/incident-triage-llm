import json
import re
import sqlite3
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .agent import AGENT_PROMPT, run_agent
from .soc_tools import tool_error

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "results/current/Dz6_memory.sqlite3"
WINDOW = 4
VALUES = {
    "handoff_queue": {queue: queue for queue in ("SOC-OPS", "SOC-MAIL", "SOC-IAM")},
    "report_style": {"brief": "краткий", "detailed": "подробный"},
}
LABELS = {"handoff_queue": "Очередь передачи", "report_style": "Формат сводки"}
MATCHES = {"handoff_queue": ("очеред", "передач", "куда отправ", "куда переда"),
           "report_style": ("формат", "стиль", "кратк", "подробн", "сводк")}
MEMORY_PROMPT = (
    "\n\nЕсли пользователь спрашивает о сохранённой очереди передачи или формате сводки, "
    "вызови recall_preference с нужным ключом и сошлись на успешном результате. "
    "При not_found верни no_data и пустой список records. Не угадывай предпочтения. "
    "Если вопрос ссылается на ранее выбранный узел, используй имя из истории. Если имени в истории нет, "
    'не подставляй другой узел. Верни {"status":"need_input","records":[]}.'
)


def namespace(value):
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", value) is None:
        raise ValueError("Идентификатор должен содержать от 1 до 32 строчных латинских букв, цифр, дефисов или подчёркиваний.")
    return value


class MemoryStore:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS preferences (
                    user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1, PRIMARY KEY (user_id, key)
                )
            """)

    def remember(self, user_id, key, value):
        user_id = namespace(user_id)
        if value not in VALUES.get(key, {}):
            raise ValueError("Для этого поля нужно выбрать значение из списка разрешённых.")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""
                INSERT INTO preferences (user_id, key, value) VALUES (?, ?, ?)
                ON CONFLICT (user_id, key) DO UPDATE
                SET value = excluded.value, revision = preferences.revision + 1
                WHERE preferences.value <> excluded.value
            """, (user_id, key, value))
            revision = conn.execute(
                "SELECT revision FROM preferences WHERE user_id = ? AND key = ?", (user_id, key),
            ).fetchone()[0]
        return {"key": key, "value": value, "revision": revision}

    def read(self, user_id):
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                "SELECT key, value, revision FROM preferences WHERE user_id = ? ORDER BY key",
                (namespace(user_id),),
            ).fetchall()
        return {key: {"key": key, "value": value, "revision": revision,
                      "label": LABELS[key], "display": VALUES[key][value]}
                for key, value, revision in rows if value in VALUES.get(key, {})}

    def forget(self, user_id, key):
        if key not in VALUES:
            raise ValueError("Неизвестный тип предпочтения.")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            deleted = conn.execute(
                "DELETE FROM preferences WHERE user_id = ? AND key = ?", (namespace(user_id), key),
            ).rowcount
        return deleted > 0


class Session:
    def __init__(self, user_id, session_id, window=WINDOW):
        self.user_id = namespace(user_id)
        self.session_id = namespace(session_id)
        self.turns = deque(maxlen=window)

    def add_turn(self, question, answer):
        self.turns.append((question, answer))

    def messages(self):
        return [{"role": role, "content": text} for turn in self.turns
                for role, text in zip(("user", "assistant"), turn)]


class RecallArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: Literal["handoff_queue", "report_style"]


RECALL_TOOL = {
    "name": "recall_preference",
    "description": "Получить подтверждённое предпочтение текущего пользователя. handoff_queue — очередь передачи, report_style — формат сводки.",
    "parameters": RecallArgs.model_json_schema(),
}


async def ask_in_session(question, session, llm, definitions, execute, store=None):
    snapshot = store.read(session.user_id) if store else {}
    relevant = {key: row["value"] for key, row in snapshot.items()
                if any(marker in question.casefold() for marker in MATCHES[key])}
    system = AGENT_PROMPT + MEMORY_PROMPT
    system += "\nПодтверждённые предпочтения для текущего вопроса\n" + json.dumps(relevant, ensure_ascii=False)

    async def execute_with_memory(name, arguments):
        if name != RECALL_TOOL["name"]:
            return await execute(name, arguments)
        try:
            key = RecallArgs.model_validate(arguments).key
        except ValidationError:
            return tool_error("invalid_arguments", "Укажите допустимый ключ настройки.")
        if key not in snapshot:
            return tool_error("not_found", "Подтверждённого предпочтения нет.")
        return {"ok": True, "data": snapshot[key]}

    result = await run_agent({"question": question}, llm, [*definitions, RECALL_TOOL], execute_with_memory,
                             system=system, history=session.messages())
    session.add_turn(question, result.answer)
    return result