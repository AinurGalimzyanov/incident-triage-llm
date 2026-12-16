import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic_core import PydanticCustomError

IncidentType = Literal["brute_force", "web_attack", "malware", "phishing", "data_exfiltration", "benign", "unknown"]
Severity = Literal["low", "medium", "high", "critical"]
SEVERITY_ORDER = ["low", "medium", "high", "critical"]


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


# Этап 2. Контракт шага 1 (классификация и параметры для маршрутизации)

Quote = Annotated[str, Field(min_length=5, max_length=300)]


class TriageDecision(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    incident_type: IncidentType = Field(
        description="основной тип инцидента; если стадий несколько, самая опасная подтвержденная")
    secondary_type: IncidentType | None = Field(
        default=None,
        description="второй возможный тип, если инцидент многостадийный или спорный; иначе null")
    confidence: float = Field(
        ge=0, le=1,
        description="уверенность в incident_type от 0 до 1; ниже 0.6, если данных мало или они противоречат друг другу")
    attack_succeeded: bool | None = Field(
        description="true - в данных есть признаки успеха атаки; false - атака не удалась или это не атака; "
                    "null - по данным нельзя понять")
    affected_hosts: list[str] = Field(
        default_factory=list, max_length=10,
        description="наши узлы (имена или IP), затронутые инцидентом; адреса атакующих сюда не входят")
    evidence: list[Quote] = Field(
        min_length=1, max_length=5,
        description="1-5 точных цитат из текста инцидента, на которых основан вывод; копировать без изменений")
    reasoning: str = Field(
        min_length=20, max_length=600,
        description="1-3 предложения на русском: почему выбран такой тип")

    @field_validator("evidence", mode="after")
    @classmethod
    def evidence_from_text(cls, quotes: list[str], info: ValidationInfo) -> list[str]:
        if any(len(q.strip()) < 5 for q in quotes):
            raise ValueError("в каждой цитате должно быть хотя бы 5 символов без внешних пробелов")
        text = (info.context or {}).get("incident_text")
        if text is not None:
            haystack = normalize(text)
            missing = [q for q in quotes if normalize(q) not in haystack]
            if missing:
                raise PydanticCustomError(
                    "not_grounded",
                    "цитаты нет в тексте инцидента: {missing}. Копируй строки из текста без изменений",
                    {"missing": "; ".join(repr(m[:80]) for m in missing)},
                )
        return quotes

    @model_validator(mode="after")
    def consistent(self):
        # собираю все нарушения сразу, чтобы модель исправила их за одну попытку
        problems = []
        if self.secondary_type is not None and self.secondary_type == self.incident_type:
            problems.append(f"secondary_type совпадает с incident_type ({self.incident_type}), "
                            "если второго типа нет, нужен null")
        if self.incident_type == "benign" and self.attack_succeeded is True:
            problems.append("incident_type=benign, но attack_succeeded=true")
        if self.incident_type == "unknown" and self.confidence > 0.6:
            problems.append(f"incident_type=unknown, но confidence={self.confidence} (должно быть не выше 0.6)")
        if problems:
            raise PydanticCustomError("business_rule", "противоречие: {details}", {"details": "; ".join(problems)})
        return self


# Схемы этапа 1 (добавлен только запрет лишних полей)


class IOCs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ips: list[str] = []
    domains: list[str] = []
    urls: list[str] = []
    hashes: list[str] = []

    def keep_only_found_in(self, text):
        text = text.lower()
        kept, removed = {}, []
        for name in ["ips", "domains", "urls", "hashes"]:
            kept[name] = []
            for value in getattr(self, name):
                value = value.strip()
                if name == "ips":
                    # чтобы 192.0.2.1 не находился внутри 192.0.2.10
                    found = re.search(rf"(?<![\d.]){re.escape(value)}(?!\d)", text) is not None
                else:
                    found = value.lower() in text
                if value and found:
                    kept[name].append(value)
                else:
                    removed.append(value)
        return IOCs(**kept), removed


class IncidentReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_type: IncidentType
    severity: Severity
    iocs: IOCs = IOCs()
    mitre_techniques: list[str] = []
    summary: str
    recommended_actions: list[str] = []
    warnings: list[str] = []


class SeverityAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Severity
    mitre_techniques: list[str] = []
    reasoning: str


class FinalText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    recommended_actions: list[str]


class RunResult(BaseModel):
    approach: str
    case_id: str = ""
    success: bool
    report: IncidentReport | None = None
    error: str | None = None
    seconds: float = 0.0
    llm_calls: int = 0
    tokens: int = 0
    removed_iocs: list[str] = []
    problems: list[str] = []
    steps: dict = Field(default_factory=dict)