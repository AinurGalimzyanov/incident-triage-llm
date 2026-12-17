import os
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
MODES = ["prompt", "json_object", "json_schema"]


class LLMError(Exception):
    pass


class SchemaNotSupported(LLMError):
    pass


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, prompt_tokens=0, completion_tokens=0):
        # в workflow два запроса идут параллельно
        with self.lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens or 0
            self.completion_tokens += completion_tokens or 0

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    message: dict | None = None


def extract_json(text):
    # иногда модель пишет ```json ... ``` или текст вокруг
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


def looks_like_unsupported(error):
    message = str(error).lower()
    return any(s in message for s in [
        "structured output", "json_schema", "response_format", "no endpoints found",
        "requested parameters", "not support",
    ])


class LLMClient:
    def __init__(self, model=None, mode=None, *, local_url=None):
        self.openrouter = local_url is None
        if self.openrouter:
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise LLMError("Нет OPENROUTER_API_KEY, создайте .env по образцу .env.example")
        else:
            address = urlsplit(local_url)
            if address.scheme != "http" or address.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise LLMError("Локальная модель должна быть доступна по HTTP на loopback-адресе")
            api_key = "local"
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        self.mode = mode or os.getenv("STRUCTURED_MODE") or "json_schema"
        if self.mode not in MODES:
            raise LLMError(f"STRUCTURED_MODE должен быть одним из {MODES}")
        self.schema_supported = None
        self.client = OpenAI(
            base_url=local_url or "https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=60,
            max_retries=2,
        )

    def complete(self, messages, response_format=None, *, tools=None, max_tokens=None):
        kwargs = {}
        if tools is not None:
            kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format
        needs_parameters = tools is not None or (response_format and response_format.get("type") == "json_schema")
        if self.openrouter and needs_parameters:
            kwargs["extra_body"] = {"provider": {"require_parameters": True}}
        start = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=max_tokens or (1500 if tools is not None else 4000),
                **kwargs,
            )
        except (openai.BadRequestError, openai.NotFoundError) as e:
            if response_format and response_format.get("type") == "json_schema" and looks_like_unsupported(e):
                raise SchemaNotSupported(str(e)) from e
            raise LLMError(f"ошибка API: {e}") from e
        except Exception as e:
            raise LLMError(f"ошибка API: {e}") from e
        if not response.choices:
            raise LLMError(f"пустой ответ API: {getattr(response, 'error', None)}")
        usage = response.usage
        message = response.choices[0].message
        return Reply(
            text=message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            seconds=time.time() - start,
            message=message.model_dump(
                include={"role", "content", "tool_calls", "reasoning_details"}, exclude_none=True
            ) if tools is not None else None,
        )

    def ask_json(self, system, user, schema, usage, context=None, format_in_prompt=True):
        from .structured import StructuredOutputError, generate

        result = generate(self, system, user, schema, usage, mode=self.mode,
                          context=context, format_in_prompt=format_in_prompt, allow_wrapped=True)
        if not result.ok:
            raise StructuredOutputError(result)
        return result.value