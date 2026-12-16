import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .schemas import IncidentType

CATALOG = Path(__file__).resolve().parents[1] / "data" / "soc_catalog.json"
Hostname = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9-]{0,62}$")]


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AssetArgs(ToolArgs):
    hostname: Hostname


class HistoryArgs(ToolArgs):
    hostname: Hostname
    limit: int = Field(ge=1, le=5)


class PlaybookArgs(ToolArgs):
    incident_type: IncidentType


def load_catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def get_asset(hostname):
    """Найти актив по имени или псевдониму и вернуть его основное имя, владельца и критичность."""
    for name, asset in load_catalog()["assets"].items():
        if hostname.lower() in [name, *asset["aliases"]]:
            return {"hostname": name, **asset}
    return None


def find_related_incidents(hostname, limit):
    """Вернуть последние обращения по основному имени узла, от нового к старому."""
    catalog = load_catalog()
    hostname = hostname.lower()
    if hostname not in catalog["assets"]:
        return None
    matches = [item for item in catalog["history"] if item["hostname"] == hostname]
    return sorted(matches, key=lambda item: item["date"], reverse=True)[:limit]


def get_playbook(incident_type):
    """Вернуть регламент SOC для указанного типа инцидента."""
    return load_catalog()["playbooks"].get(incident_type)


TOOLS = {
    "get_asset": (get_asset, AssetArgs),
    "find_related_incidents": (find_related_incidents, HistoryArgs),
    "get_playbook": (get_playbook, PlaybookArgs),
}


def tool_definitions():
    return [
        {"name": name, "description": function.__doc__, "parameters": args.model_json_schema()}
        for name, (function, args) in TOOLS.items()
    ]


def tool_error(code, message):
    return {"ok": False, "error": code, "message": message}


def call_tool(name, arguments):
    if name not in TOOLS:
        return tool_error("tool_not_allowed", "Инструмент отсутствует в списке разрешённых.")
    function, schema = TOOLS[name]
    try:
        args = schema.model_validate(arguments)
    except ValidationError as error:
        fields = ", ".join(f"{e['loc'][0] if e['loc'] else 'arguments'} ({e['type']})"
                           for e in error.errors(include_input=False, include_url=False))
        return tool_error("invalid_arguments", f"Проверьте аргументы по схеме: {fields[:240]}.")
    try:
        data = function(**args.model_dump())
    except (OSError, ValueError, KeyError, TypeError):
        return tool_error("catalog_unavailable", "Локальный справочник недоступен.")
    if data is None:
        return tool_error("not_found", "Запись не найдена в справочнике.")
    return {"ok": True, "data": data}