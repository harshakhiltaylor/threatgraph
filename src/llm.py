"""Local Ollama LLM client: structured output, validation retry, sqlite cache, usage timing."""

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from src.config import Role, Settings

__all__ = [
    "LLM",
    "FakeLLM",
    "LLMFailure",
    "LLMItem",
    "OllamaLLM",
    "Role",
    "UsageTracker",
    "ensure_model",
]

T = TypeVar("T", bound=BaseModel)

FailureReason = Literal["invalid_json", "timeout", "http_error"]


class LLMFailure(Exception):
    def __init__(self, reason: FailureReason, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class LLMItem:
    id: str
    system: str
    user: str


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0
        self.by_role: dict[str, int] = {}

    def add(
        self, role: str, prompt_tokens: int, completion_tokens: int, seconds: float
    ) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.seconds += seconds
            self.by_role[role] = self.by_role.get(role, 0) + 1

    def add_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1


class LLM(Protocol):
    tracker: UsageTracker

    def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        role: Role,
        max_tokens: int = 4096,
    ) -> T: ...

    def text(
        self, *, system: str, user: str, role: Role, max_tokens: int = 4096
    ) -> str: ...

    def map_structured(
        self,
        items: list[LLMItem],
        *,
        schema: type[T],
        role: Role,
        max_tokens: int = 4096,
    ) -> dict[str, "T | LLMFailure"]: ...


def _map_structured[M: BaseModel](
    llm: Any,
    items: list[LLMItem],
    schema: type[M],
    role: Role,
    workers: int,
    max_tokens: int = 4096,
) -> dict[str, "M | LLMFailure"]:
    def one(item: LLMItem) -> "M | LLMFailure":
        try:
            return llm.structured(
                system=item.system,
                user=item.user,
                schema=schema,
                role=role,
                max_tokens=max_tokens,
            )
        except LLMFailure as e:
            return e
        except Exception as e:  # noqa: BLE001 - never let one item sink the batch
            return LLMFailure("http_error", f"{type(e).__name__}: {e}")

    if workers <= 1 or len(items) <= 1:
        return {it.id: one(it) for it in items}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip((it.id for it in items), pool.map(one, items)))


class OllamaLLM:
    """Ollama client. Retry budget (each class retried once, per spec): a timeout/connection
    error is retried once per HTTP exchange, and an invalid structured reply is retried once
    with a new exchange. Worst case a structured call makes 4 POSTs (2 per exchange); a
    think-400 downgrade can add one more POST per exchange, so at most 6.
    """

    def __init__(
        self, settings: Settings, cache_path: Path, client: httpx.Client | None = None
    ):
        self.settings = settings
        self.tracker = UsageTracker()
        self._client = client or httpx.Client(timeout=settings.llm_timeout_s)
        self._url = settings.ollama_url.rstrip("/") + "/api/chat"
        self._no_think_models: set[str] = set()
        self._think_lock = threading.Lock()
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db_lock = threading.Lock()
        with self._db_lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, content TEXT NOT NULL)"
            )

    # --- cache -------------------------------------------------------------
    @staticmethod
    def _key(
        model: str, system: str, user: str, schema_name: str, schema_json: str
    ) -> str:
        raw = json.dumps([model, system, user, schema_name, schema_json])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cache_get(self, key: str) -> str | None:
        with self._db_lock:
            row = self._db.execute(
                "SELECT content FROM cache WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row else None

    def _cache_put(self, key: str, content: str) -> None:
        with self._db_lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO cache (key, content) VALUES (?, ?)",
                (key, content),
            )

    # --- transport ---------------------------------------------------------
    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        """POST with one retry on timeout/connection error; map failures to LLMFailure."""
        last: Exception | None = None
        for _ in range(2):
            try:
                return self._client.post(self._url, json=payload)
            except httpx.TransportError as e:
                last = e
        raise LLMFailure("timeout", f"{type(last).__name__}: {last}")

    def _chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        fmt: dict | None,
        max_tokens: int,
        role: str,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0,
                "num_ctx": self.settings.llm_num_ctx,
                "num_predict": max_tokens,
            },
        }
        if fmt is not None:
            payload["format"] = fmt
        with self._think_lock:
            think_ok = model not in self._no_think_models
        if think_ok:
            payload["think"] = False
        start = time.monotonic()
        resp = self._post(payload)
        if resp.status_code == 400 and "think" in payload and "think" in resp.text:
            with self._think_lock:
                self._no_think_models.add(model)
            del payload["think"]
            resp = self._post(payload)
        if resp.status_code >= 400:
            raise LLMFailure(
                "http_error", f"HTTP {resp.status_code}: {resp.text[:300]}"
            )
        try:
            data = resp.json()
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as e:
            raise LLMFailure("http_error", f"malformed Ollama reply: {e}") from e
        self.tracker.add(
            role,
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0),
            time.monotonic() - start,
        )
        return content

    # --- public API --------------------------------------------------------
    def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        role: Role,
        max_tokens: int = 4096,
    ) -> T:
        model = self.settings.model_for(role)
        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True)
        key = self._key(model, system, user, schema.__name__, schema_json)
        cached = self._cache_get(key)
        if cached is not None:
            try:
                result = schema.model_validate_json(cached)
            except ValidationError:
                pass  # stale/corrupt entry: fall through and recompute
            else:
                self.tracker.add_cache_hit()
                return result
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        fmt = schema.model_json_schema()
        content = self._chat(
            model=model, messages=messages, fmt=fmt, max_tokens=max_tokens, role=role
        )
        try:
            result = schema.model_validate_json(content)
        except ValidationError as err:
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"Your reply was invalid: {err}\nReturn only corrected JSON matching the schema.",
                },
            ]
            content = self._chat(
                model=model,
                messages=messages,
                fmt=fmt,
                max_tokens=max_tokens,
                role=role,
            )
            try:
                result = schema.model_validate_json(content)
            except ValidationError as err2:
                raise LLMFailure("invalid_json", str(err2)[:300]) from err2
        self._cache_put(key, content)
        return result

    def text(
        self, *, system: str, user: str, role: Role, max_tokens: int = 4096
    ) -> str:
        model = self.settings.model_for(role)
        key = self._key(model, system, user, "", "")
        cached = self._cache_get(key)
        if cached is not None:
            self.tracker.add_cache_hit()
            return cached
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        content = self._chat(
            model=model, messages=messages, fmt=None, max_tokens=max_tokens, role=role
        )
        self._cache_put(key, content)
        return content

    def map_structured(
        self,
        items: list[LLMItem],
        *,
        schema: type[T],
        role: Role,
        max_tokens: int = 4096,
    ) -> dict[str, "T | LLMFailure"]:
        return _map_structured(
            self, items, schema, role, self.settings.llm_workers, max_tokens
        )

    def close(self) -> None:
        self._client.close()
        with self._db_lock:
            self._db.close()


def ensure_model(settings: Settings, client: httpx.Client | None = None) -> None:
    """Raise RuntimeError unless every configured model is already pulled. Never pulls."""
    wanted = {settings.llm_model} | {
        m
        for m in (
            settings.extract_model,
            settings.answer_model,
            settings.judge_model,
            settings.router_model,
        )
        if m
    }
    url = settings.ollama_url.rstrip("/") + "/api/tags"
    try:
        resp = (client or httpx).get(url, timeout=10.0)
        resp.raise_for_status()
        names = {m["name"] for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError) as e:
        raise RuntimeError(f"cannot reach Ollama at {settings.ollama_url}: {e}") from e
    have = names | {n.removesuffix(":latest") for n in names}
    for model in sorted(wanted):
        if model not in have:
            raise RuntimeError(
                f"model {model!r} not found in Ollama; run: ollama pull {model}"
            )


class FakeLLM:
    """Test double. `responses` is a dict or a callable(system, user, schema) -> value.

    Dict lookup order: schema name, then role. An Exception instance is raised.
    """

    def __init__(
        self, responses: "dict[str, Any] | Callable[[str, str, type | None], Any]"
    ):
        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.tracker = UsageTracker()
        self.workers = 1
        self._lock = threading.Lock()

    def _respond(
        self,
        system: str,
        user: str,
        schema: type | None,
        role: str,
        max_tokens: int | None = None,
    ) -> Any:
        with self._lock:
            call = {"system": system, "user": user, "schema": schema, "role": role}
            if max_tokens is not None:
                call["max_tokens"] = max_tokens
            self.calls.append(call)
            self.tracker.add(role, 0, 0, 0.0)
        if callable(self.responses):
            value = self.responses(system, user, schema)
        else:
            name = schema.__name__ if schema is not None else None
            if name in self.responses:
                value = self.responses[name]
            elif role in self.responses:
                value = self.responses[role]
            else:
                raise KeyError(
                    f"FakeLLM has no response for schema={name!r} role={role!r}"
                )
        if isinstance(value, Exception):
            raise value
        return value

    def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        role: Role,
        max_tokens: int = 4096,
    ) -> T:
        return self._respond(system, user, schema, role)

    def text(
        self, *, system: str, user: str, role: Role, max_tokens: int = 4096
    ) -> str:
        return self._respond(system, user, None, role, max_tokens)

    def map_structured(
        self,
        items: list[LLMItem],
        *,
        schema: type[T],
        role: Role,
        max_tokens: int = 4096,
    ) -> dict[str, "T | LLMFailure"]:
        return _map_structured(self, items, schema, role, self.workers, max_tokens)
