"""Model clients. Every agent turn is one structured call: a Pydantic schema in, a validated object out.

- AnthropicLLM: Claude Opus through the Anthropic API (structured outputs, cached system prompt, effort).
- LocalLLM: Qwen on MLX behind the local server in `agentee.llm_local` (grammar-constrained JSON).
- MockLLM: scripted answers for tests.

`converse` returns (parsed, CallRecord); the harness stores the record in `model_calls`.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from agentee.config import Settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Connection or service failure: the task can be retried later. `record` is the failed call, for the log."""

    def __init__(self, message: str, record: "CallRecord | None" = None):
        super().__init__(message)
        self.record = record


class LLMOutputError(LLMError):
    """The model answered but the answer is unusable (malformed, truncated, refused)."""


@dataclass
class CallRecord:
    agent: str
    model: str                      # model name as served (API name or local label with revision)
    prompt_sha256: str
    request: str
    response: dict | None = None
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    latency_ms: int | None = None
    error: str | None = None
    model_id: str | None = None     # registered model id (config: models; work plan A2)
    params: dict | None = None      # call settings: effort, max_tokens; local: batch_size, batch_active

    @property
    def tokens(self) -> int:
        return sum(n or 0 for n in (self.input_tokens, self.output_tokens, self.cache_read, self.cache_write))


def prompt_sha(system: str, messages: list[dict], schema: type[BaseModel]) -> str:
    payload = json.dumps({"s": system, "m": messages, "f": schema.model_json_schema()}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class AnthropicLLM:
    def __init__(self, s: Settings, cfg: dict):
        import anthropic

        self.model_id = cfg["model_id"]
        self.model = cfg["api_model"]
        self.max_tokens = cfg.get("max_tokens", 16000)
        self.fallbacks = cfg.get("fallbacks", True)
        self.concurrency = cfg.get("concurrency", 4)
        key = s.secret("ANTHROPIC_API_KEY")
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(max_retries=4, **({"api_key": key} if key else {}))

    def converse(self, agent: str, system: str, messages: list[dict], schema: type[T], effort: str) -> tuple[T, CallRecord]:
        a = self._anthropic
        rec = CallRecord(agent=agent, model=self.model, prompt_sha256=prompt_sha(system, messages, schema),
                         request=messages[-1]["content"], model_id=self.model_id,
                         params={"effort": effort, "max_tokens": self.max_tokens})
        req: dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens,
                                   system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                   messages=messages, output_format=schema, output_config={"effort": effort})
        t0 = time.monotonic()
        try:
            if self.fallbacks:
                resp = self._client.beta.messages.parse(**req, betas=["server-side-fallback-2026-07-01"],
                                                        fallbacks="default")
            else:
                resp = self._client.messages.parse(**req)
        except a.BadRequestError as exc:  # a malformed request is a bug, not a transient failure
            rec.error = f"bad request: {exc.message}"
            raise LLMOutputError(rec.error, rec) from exc
        except (a.APIStatusError, a.APIConnectionError) as exc:
            rec.error = f"{type(exc).__name__}: {exc}"
            raise LLMError(rec.error, rec) from exc
        finally:
            rec.latency_ms = int((time.monotonic() - t0) * 1000)
        rec.model = getattr(resp, "model", self.model)
        rec.stop_reason = resp.stop_reason
        u = resp.usage
        rec.input_tokens, rec.output_tokens = u.input_tokens, u.output_tokens
        rec.cache_read = getattr(u, "cache_read_input_tokens", None)
        rec.cache_write = getattr(u, "cache_creation_input_tokens", None)
        if resp.stop_reason in ("refusal", "max_tokens"):
            rec.error = resp.stop_reason
            raise LLMOutputError(f"{agent}: {resp.stop_reason}", rec)
        parsed = resp.parsed_output
        if parsed is None:
            rec.error = "no parsed output"
            raise LLMOutputError(f"{agent}: response did not match {schema.__name__}", rec)
        rec.response = parsed.model_dump(mode="json")
        return parsed, rec


class LocalLLM:
    """Client of the local Qwen server (`python -m agentee.llm_local`). Thinking mode off, greedy decoding."""

    def __init__(self, s: Settings, cfg: dict):
        import httpx

        self.model_id = cfg["model_id"]
        self.max_tokens = cfg.get("max_tokens", 8192)
        self.concurrency = cfg.get("concurrency", 1)
        self._http = httpx.Client(base_url=f"http://{cfg['host']}:{cfg['port']}", timeout=httpx.Timeout(3600, connect=5))
        try:
            health = self._http.get("/health").json()
        except httpx.HTTPError as exc:
            raise LLMError(f"no local model server on {cfg['host']}:{cfg['port']} "
                           f"(start it with: python -m agentee.llm_local)") from exc
        self.model = health["model"]

    def converse(self, agent: str, system: str, messages: list[dict], schema: type[T], effort: str) -> tuple[T, CallRecord]:
        import httpx

        rec = CallRecord(agent=agent, model=self.model, prompt_sha256=prompt_sha(system, messages, schema),
                         request=messages[-1]["content"], model_id=self.model_id,
                         params={"max_tokens": self.max_tokens})
        full_system = system + "\n\nAnswer with one JSON object conforming to this JSON Schema:\n" + \
            json.dumps(schema.model_json_schema(), ensure_ascii=False)
        try:
            r = self._http.post("/generate", json={"system": full_system, "messages": messages,
                                                   "json_schema": schema.model_json_schema(), "max_tokens": self.max_tokens})
            r.raise_for_status()
        except httpx.HTTPError as exc:
            rec.error = f"local server: {exc}"
            raise LLMError(rec.error, rec) from exc
        out = r.json()
        # PostgreSQL text and jsonb cannot hold NUL; the grammar allows it inside JSON strings, so drop it here.
        out["text"] = out["text"].replace("\\u0000", "").replace("\x00", "")
        rec.input_tokens, rec.output_tokens, rec.latency_ms = out["input_tokens"], out["output_tokens"], out["latency_ms"]
        rec.cache_read = out.get("cache_read", 0)
        rec.params |= {"batch_size": out.get("batch_size", 1), "batch_active": out.get("batch_active", 1)}
        rec.stop_reason = "end_turn" if out["complete"] else "max_tokens"
        if not out["complete"]:
            rec.error = "max_tokens"
            rec.response = {"raw": out["text"][-2000:]}
            raise LLMOutputError(f"{agent}: truncated", rec)
        try:
            parsed = schema.model_validate_json(out["text"])
        except ValidationError as exc:
            rec.error = f"schema: {exc.error_count()} errors"
            rec.response = {"raw": out["text"][-2000:]}
            raise LLMOutputError(f"{agent}: {rec.error}", rec) from exc
        rec.response = parsed.model_dump(mode="json")
        return parsed, rec


@dataclass
class MockLLM:
    """responder(agent, system, messages, schema) -> dict. `model_id` must be a registered model (foreign key):
    tests pass the id of the profile's model the mock stands in for."""
    responder: Callable[[str, str, list[dict], type[BaseModel]], dict]
    model: str = "mock"
    model_id: str = "mock"
    concurrency: int = 1
    calls: list[CallRecord] = field(default_factory=list)

    def converse(self, agent, system, messages, schema, effort):
        rec = CallRecord(agent=agent, model=self.model, prompt_sha256=prompt_sha(system, messages, schema),
                         request=messages[-1]["content"], stop_reason="end_turn", input_tokens=0, output_tokens=0,
                         latency_ms=0, model_id=self.model_id, params={"mock": True, "concurrency": self.concurrency})
        self.calls.append(rec)
        try:
            parsed = schema.model_validate(self.responder(agent, system, messages, schema))
        except ValidationError as exc:
            rec.error = "schema"
            raise LLMOutputError(str(exc), rec) from exc
        rec.response = parsed.model_dump(mode="json")
        return parsed, rec


CLIENTS = {"anthropic": AnthropicLLM, "local_mlx": LocalLLM}


def make_llm(s: Settings, agent: str = "extractor"):
    """The client of the model the profile assigns to `agent` (config: profiles.<p>.agents.<agent>.model)."""
    cfg = s.agent_model(agent)
    client = CLIENTS.get(cfg["provider"])
    if client is None:  # openai, google, hf_server: interface planned (work plan §4.2), not built yet
        raise SystemExit(f"provider {cfg['provider']} (model {cfg['model_id']}) has no client yet")
    return client(s, cfg)


def make_llms(s: Settings) -> dict:
    """One client per agent; agents assigned the same model share one client."""
    by_model: dict = {}
    out = {}
    for a in ("extractor", "resolver", "verifier"):
        mid = s.agent_cfg(a)["model"]
        if mid not in by_model:
            by_model[mid] = make_llm(s, a)
        out[a] = by_model[mid]
    return out
