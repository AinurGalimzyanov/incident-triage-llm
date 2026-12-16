import json
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from .llm import LLMError, SchemaNotSupported, Usage, extract_json

MAX_RETRIES = 2

# JSON Schema для провайдера

# длины строк в strict-режиме понимают не все провайдеры: пишу их в description, проверяет Pydantic
HINT_ONLY = ("minLength", "maxLength")


def strict_json_schema(model):
    schema = model.model_json_schema()

    def fix(node):
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            # рядом с $ref другие ключи в strict-режиме не разрешены
            for key in [k for k in node if k != "$ref"]:
                del node[key]
            return
        node.pop("default", None)
        node.pop("title", None)
        if any(key in node for key in HINT_ONLY):
            low, high = node.pop("minLength", 0), node.pop("maxLength", "любой")
            node["description"] = (node.get("description", "") + f" (длина от {low} до {high} символов)").strip()
        if node.get("type") == "object" or "properties" in node:
            properties = node.get("properties", {})
            node["additionalProperties"] = False
            node["required"] = list(properties)  # strict: обязательны все, необязательность = null в типе
            for value in properties.values():
                fix(value)
        fix(node.get("items"))
        for key in ("anyOf", "oneOf", "allOf"):
            for value in node.get(key, []):
                fix(value)
        for value in node.get("$defs", {}).values():
            fix(value)

    fix(schema)
    return schema


def response_format(schema, mode):
    if mode == "json_object":
        return {"type": "json_object"}
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "strict": True, "schema": strict_json_schema(schema)},
        }
    return None


# Описание формата текстом (для режимов prompt и json_object)

TYPE_NAMES = {"string": "строка", "number": "число", "integer": "целое число", "boolean": "true или false",
              "null": "null", "object": "объект"}


def _type_text(node):
    if "$ref" in node:
        return f"объект {node['$ref'].split('/')[-1]}"
    if "enum" in node:
        return "одно из: " + ", ".join(json.dumps(v, ensure_ascii=False) for v in node["enum"])
    if "anyOf" in node:
        return " или ".join(_type_text(n) for n in node["anyOf"])
    if node.get("type") == "array":
        items = node.get("items", {})
        return f"список ({_type_text(items)}{_limits_text(items)})"
    return TYPE_NAMES.get(node.get("type"), "значение")


def _limits_text(node):
    parts = []
    if "minimum" in node and "maximum" in node:
        parts.append(f"от {node['minimum']} до {node['maximum']}")
    if "minItems" in node or "maxItems" in node:
        parts.append(f"элементов от {node.get('minItems', 0)} до {node.get('maxItems', 'любого числа')}")
    if "minLength" in node or "maxLength" in node:
        parts.append(f"длина от {node.get('minLength', 0)} до {node.get('maxLength', 'любой')} символов")
    for option in node.get("anyOf", []):
        parts.append(_limits_text(option).strip(", "))
    parts = [p for p in parts if p]
    return (", " + ", ".join(parts)) if parts else ""


def _skeleton(node, defs):
    if "$ref" in node:
        return _skeleton(defs[node["$ref"].split("/")[-1]], defs)
    if "anyOf" in node:
        return _skeleton(next((n for n in node["anyOf"] if n.get("type") != "null"), {}), defs)
    if node.get("type") == "object":
        return {k: _skeleton(v, defs) for k, v in node.get("properties", {}).items()}
    if node.get("type") == "array":
        return []
    if node.get("type") in ("number", "integer"):
        return 0.0
    if node.get("type") == "boolean":
        return False
    return "..."


def _fields_text(node):
    required = set(node.get("required", []))
    lines = []
    for name, prop in node.get("properties", {}).items():
        need = "обязательное" if name in required else "необязательное"
        description = f"; {prop['description']}" if prop.get("description") else ""
        lines.append(f'- "{name}" ({need}): {_type_text(prop)}{_limits_text(prop)}{description}')
    return lines


def format_instructions(schema):
    js = schema.model_json_schema()
    defs = js.get("$defs", {})
    lines = ["Ответь только JSON-объектом, без markdown и пояснений. Поля:"]
    lines += _fields_text(js)
    for name, sub in defs.items():
        lines.append(f"Объект {name}:")
        lines += ["  " + line for line in _fields_text(sub)]
    lines.append("Других полей не добавляй.")
    lines.append("Структура ответа: " + json.dumps(_skeleton(js, defs), ensure_ascii=False))
    return "\n".join(lines)


def build_messages(system, user, schema, mode, format_in_prompt):
    if not format_in_prompt:
        if mode == "json_schema":
            system += f"\n\nОтветь JSON-объектом по переданной схеме {schema.__name__}."
        else:
            system += "\n\n" + format_instructions(schema)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# Проверка ответа и причины ошибок

ERROR_KINDS = {
    "api": "ошибка API",
    "empty": "пустой ответ",
    "json_syntax": "некорректный JSON",
    "schema": "не соответствует схеме (поля, типы, ограничения)",
    "business_rule": "нарушены правила согласованности полей",
    "grounding": "цитаты не найдены в тексте инцидента",
}

def describe_errors(error: ValidationError):
    lines = []
    for e in error.errors(include_url=False, include_input=False):
        loc = ".".join(str(x) for x in e["loc"]) or "весь объект"
        lines.append(f"{loc}: {e['msg']}")
    return lines


def error_kind(error: ValidationError):
    types = {e["type"] for e in error.errors()}
    if types - {"business_rule", "not_grounded"}:
        return "schema"
    if "business_rule" in types:
        return "business_rule"
    return "grounding"


@dataclass
class Check:
    value: BaseModel | None
    kind: str | None
    errors: list[str]
    json_ok: bool


def reject_non_json(value):
    raise ValueError(f"{value} не входит в синтаксис JSON")


def validate(text, schema, context=None, *, allow_wrapped=False):
    if not text.strip():
        return Check(None, "empty", ["модель вернула пустой ответ"], False)
    try:
        try:
            data = json.loads(text, parse_constant=reject_non_json)
        except json.JSONDecodeError:
            if not allow_wrapped:
                raise
            data = json.loads(extract_json(text), parse_constant=reject_non_json)
    except ValueError as e:
        return Check(None, "json_syntax", [str(e)], False)
    try:
        return Check(schema.model_validate(data, context=context), None, [], True)
    except ValidationError as e:
        return Check(None, error_kind(e), describe_errors(e), True)


def feedback(kind, errors):
    lines = "\n".join(f"- {e}" for e in errors[:10])
    return (f"Ответ не прошел проверку: {ERROR_KINDS[kind]}.\nОшибки:\n{lines}\n"
            "Исправь эти ошибки и верни JSON-объект целиком, без markdown и пояснений.")


# Результат и генерация с повторами


@dataclass
class Attempt:
    number: int
    raw: str
    ok: bool
    kind: str | None = None
    errors: list[str] = field(default_factory=list)
    json_ok: bool = False
    tampered: bool = False
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class StructuredResult:
    mode: str
    value: BaseModel | None = None
    attempts: list[Attempt] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self):
        return self.value is not None

    @property
    def retries(self):
        return max(0, len(self.attempts) - 1)

    @property
    def seconds(self):
        return sum(a.seconds for a in self.attempts)

    def error_text(self):
        if self.ok:
            return ""
        if not self.attempts:
            return "нет попыток"
        last = self.attempts[-1]
        if last.kind == "api":
            return last.errors[0] if last.errors else "ошибка API"
        return (f"результат не прошел проверку после {len(self.attempts)} попыток "
                f"({ERROR_KINDS[last.kind]}): {'; '.join(last.errors)[:300]}")

    def summary(self):
        return {
            "mode": self.mode,
            "ok": self.ok,
            "retries": self.retries,
            "notes": self.notes,
            "attempts": [
                {"n": a.number, "ok": a.ok, "kind": a.kind, "errors": a.errors, "tampered": a.tampered}
                for a in self.attempts
            ],
        }


class StructuredOutputError(LLMError):
    def __init__(self, result: StructuredResult):
        self.result = result
        super().__init__(result.error_text())


def generate(llm, system, user, schema, usage=None, *, mode="json_schema",
             context=None, format_in_prompt=False, allow_wrapped=False, tamper=None):
    usage = usage if usage is not None else Usage()
    notes = []
    if mode == "json_schema" and getattr(llm, "schema_supported", None) is False:
        mode = "json_object"
        notes.append("модель не поддерживает json_schema (выяснено раньше), использован json_object")
    result = StructuredResult(mode=mode, notes=notes)
    messages = build_messages(system, user, schema, mode, format_in_prompt)

    number = 0
    while number <= MAX_RETRIES:
        number += 1
        start = time.time()
        try:
            reply = llm.complete(messages, response_format(schema, mode))
        except SchemaNotSupported as e:
            usage.add()
            if mode != "json_schema":
                result.attempts.append(Attempt(number, "", False, "api", [str(e)], seconds=time.time() - start))
                break
            llm.schema_supported = False
            result.notes.append(f"json_schema не поддерживается, переключение на json_object: {str(e)[:200]}")
            mode = result.mode = "json_object"
            messages[:2] = build_messages(system, user, schema, mode, format_in_prompt)
            number -= 1
            continue
        except LLMError as e:
            usage.add()
            result.attempts.append(Attempt(number, "", False, "api", [str(e)[:500]], seconds=time.time() - start))
            break  # сеть и 429 уже повторил клиент openai, дальше смысла нет
        if mode == "json_schema":
            llm.schema_supported = True
        usage.add(reply.prompt_tokens, reply.completion_tokens)

        text = reply.text
        tampered = False
        if tamper is not None:
            changed = tamper(number, text)
            tampered = changed != text
            text = changed

        check = validate(text, schema, context, allow_wrapped=allow_wrapped)
        result.attempts.append(Attempt(
            number=number, raw=text, ok=check.value is not None, kind=check.kind, errors=check.errors,
            json_ok=check.json_ok, tampered=tampered, seconds=time.time() - start,
            prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
        ))
        if check.value is not None:
            result.value = check.value
            break
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": feedback(check.kind, check.errors)},
        ]
    return result


# Управляемые ошибки для демонстрации retry (подменяют ответ модели)


def _edit_json(text, **changes):
    try:
        data = json.loads(extract_json(text))
    except json.JSONDecodeError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.update(changes)
    return json.dumps(data, ensure_ascii=False)


def bad_values(text):
    return _edit_json(text, incident_type="ransomware", confidence=1.7, comment="лишнее поле")


def broken_json(text):
    return text[: max(1, len(text) // 2)]


def contradiction(text):
    return _edit_json(text, incident_type="benign", secondary_type="benign", attack_succeeded=True)


def fake_evidence(text):
    return _edit_json(text, evidence=["Accepted password for root from 10.66.6.6 port 22"])


TAMPERS = {
    "bad_values_once": (lambda n, t: bad_values(t) if n == 1 else t,
                        "1-я попытка: тип ransomware, confidence=1.7, лишнее поле (ошибки схемы)"),
    "broken_json_once": (lambda n, t: broken_json(t) if n == 1 else t,
                         "1-я попытка: ответ обрезан на середине (некорректный JSON)"),
    "contradiction_once": (lambda n, t: contradiction(t) if n == 1 else t,
                           "1-я попытка: benign + attack_succeeded=true + secondary_type=benign (бизнес-правила)"),
    "fake_evidence_once": (lambda n, t: fake_evidence(t) if n == 1 else t,
                           "1-я попытка: цитата, которой нет в логах (проверка по тексту)"),
    "always_bad": (lambda n, t: bad_values(t),
                   "все попытки: ошибки схемы, retry исчерпывается"),
}