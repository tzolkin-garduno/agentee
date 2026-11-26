"""The agent harness: one task = a loop of {thought, action} steps, actions are tool calls or the final answer.

The model decides; the harness holds the tools, enforces the guards and records everything:
`agent_runs` (one row per task), `agent_steps` (one row per step), `model_calls` (one row per call).
Claude and Qwen get the same step schema. Tools only read; the final answer is written by the stage code.

Guards live in two places:
- a tool may refuse a request (ToolError) and the model sees why;
- `check_final(answer, state)` may refuse a final answer (e.g. SAME without having opened the profile),
  and the model gets another step to fix it.
When the step budget runs out, `fallback(state)` gives the outcome (e.g. DIFFERENT with low confidence).
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Union

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, create_model

from agentee.llm import CallRecord, LLMError, LLMOutputError
from agentee.queries import q
from agentee.work import current as current_work

FINAL = "final_answer"


class ToolError(Exception):
    """A request the tool refuses (unknown id, guard). The model sees the message and can correct itself."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable[[Any, dict], Any]          # (args, state) -> result


@dataclass(frozen=True)
class AgentSpec:
    name: str
    system: str
    tools: tuple[Tool, ...]
    final_schema: type[BaseModel]
    effort: str = "medium"
    max_steps: int = 4
    check_final: Callable[[Any, dict], str | None] | None = None
    fallback: Callable[[dict], BaseModel | None] | None = None
    final_hint: str = "your decision"


@dataclass
class AgentResult:
    agent_run_id: str
    status: str            # COMPLETED, FALLBACK, FAILED
    answer: BaseModel | None
    reason: str | None
    steps: int
    tokens: int
    state: dict = field(default_factory=dict)


def _tag(name: str):
    def as_enum(schema: dict) -> None:
        schema.pop("const", None)
        schema.update(type="string", enum=[name])
    return Literal[name], Field(json_schema_extra=as_enum)


def step_schema(spec: AgentSpec, max_thought: int) -> type[BaseModel]:
    closed = ConfigDict(extra="forbid")
    actions = [create_model(f"Call_{t.name}", __config__=closed, tool=_tag(t.name), args=(t.args, ...))
               for t in spec.tools]
    actions.append(create_model("Final", __config__=closed, tool=_tag(FINAL), answer=(spec.final_schema, ...)))
    action_t = Union[tuple(actions)] if len(actions) > 1 else actions[0]
    return create_model(f"{spec.name}_step", __config__=closed,
                        thought=(str, Field(description="One or two short sentences: what you know, what you do next",
                                            json_schema_extra={"maxLength": max_thought})),
                        action=(action_t, ...))


def system_prompt(spec: AgentSpec) -> str:
    tools = "\n".join(
        f"- {t.name}: {t.description} Arguments: "
        + (", ".join(f"{k} ({v.description or 'text'})" for k, v in t.args.model_fields.items()) or "none")
        for t in spec.tools) or "- (none)"
    return f"""{spec.system}

HOW YOU WORK
You work in steps. Each step is a JSON object: a short thought, then exactly one action. After a tool call you
receive its result, then you take the next step. Finish with the action {FINAL} carrying {spec.final_hint}.
Tools (read-only):
{tools}
Rules: keep the thought to one or two sentences. Use only the task and tool results; never invent IDs or
quote text you have not seen. Don't repeat a call with the same arguments. Each result says how many steps
are left; finish before they run out."""


class Trace:
    """Writes runs, steps and calls. Use a connection of its own in autocommit."""

    def __init__(self, conn):
        self.conn = conn

    def start(self, agent: str, task_key: str, model_id: str, task: str, prompt_sha256: str | None = None) -> str:
        rid = f"{agent[:3]}_{uuid.uuid4().hex[:12]}"
        self.conn.execute(q("trace.run_start"), {"agent_run_id": rid, "agent": agent, "task_key": task_key,
                                                 "model_id": model_id, "task": task, "prompt_sha256": prompt_sha256,
                                                 "work_item_id": current_work().get("work_item_id")})
        return rid

    def call(self, rid: str | None, rec: CallRecord) -> None:
        self.conn.execute(q("trace.call_insert"), {
            "agent_run_id": rid, "agent": rec.agent, "model_id": rec.model_id, "served_model": rec.model,
            "prompt_sha256": rec.prompt_sha256,
            "input_tokens": rec.input_tokens, "output_tokens": rec.output_tokens, "cache_read": rec.cache_read,
            "cache_write": rec.cache_write, "latency_ms": rec.latency_ms, "stop_reason": rec.stop_reason,
            "error": rec.error, "request": rec.request[-20000:], "params": Jsonb(rec.params) if rec.params else None,
            **{k: current_work().get(k) for k in ("doc_id", "stage", "work_item_id")},
            "response": Jsonb(rec.response) if rec.response is not None else None})

    def step(self, rid: str, ordinal: int, kind: str, thought=None, tool=None, args=None, observation=None, error=None):
        self.conn.execute(q("trace.step_insert"), {
            "agent_run_id": rid, "ordinal": ordinal, "kind": kind, "thought": thought, "tool": tool,
            "args": Jsonb(args) if args is not None else None, "observation": observation, "error": error})

    def finish(self, rid: str, status: str, reason: str | None, answer: BaseModel | None, steps: int, tokens: int):
        self.conn.execute(q("trace.run_finish"), {
            "agent_run_id": rid, "status": status, "reason": reason, "steps": steps, "tokens": tokens,
            "answer": Jsonb(answer.model_dump(mode="json")) if answer is not None else None})


class Harness:
    def __init__(self, llm, trace: Trace, max_observation_chars: int = 4000, max_thought_chars: int = 300):
        self.llm = llm
        self.trace = trace
        self.max_obs = max_observation_chars
        self.max_thought = max_thought_chars

    def run(self, spec: AgentSpec, task_key: str, task: str, state: dict | None = None) -> AgentResult:
        state = state if state is not None else {}
        system = system_prompt(spec)
        schema = step_schema(spec, self.max_thought)
        tools = {t.name: t for t in spec.tools}
        rid = self.trace.start(spec.name, task_key, self.llm.model_id, task,
                               hashlib.sha256(system.encode()).hexdigest())
        messages: list[dict] = [{"role": "user", "content": task}]
        seen: set[str] = set()
        tokens = 0
        bad_outputs = 0

        def end(status, answer, reason, steps):
            self.trace.finish(rid, status, reason, answer, steps, tokens)
            return AgentResult(rid, status, answer, reason, steps, tokens, state)

        for n in range(1, spec.max_steps + 1):
            left = spec.max_steps - n

            def observe(kind, output, text, thought=None, tool=None, args=None, error=None):
                if len(text) > self.max_obs:
                    text = text[:self.max_obs] + f"\n[cut: {len(text) - self.max_obs} more characters]"
                obs = f"Result:\n{text}\n\nSteps left: {left}."
                self.trace.step(rid, n, kind, thought, tool, args, obs, error)
                messages.extend([{"role": "assistant", "content": output}, {"role": "user", "content": obs}])

            try:
                step, rec = self.llm.converse(spec.name, system, messages, schema, spec.effort)
            except LLMOutputError as exc:
                if exc.record:
                    tokens += exc.record.tokens
                    self.trace.call(rid, exc.record)
                bad_outputs += 1
                if bad_outputs >= 2 or left == 0:
                    self.trace.step(rid, n, "INVALID", error=str(exc)[:500])
                    return end("FAILED", None, f"model_output: {str(exc)[:200]}", n)
                observe("INVALID", "[unusable output]", "Your last step could not be used (too long, cut off or "
                        "malformed). Write a shorter step.", error=str(exc)[:500])
                continue
            except LLMError as exc:
                if exc.record:
                    self.trace.call(rid, exc.record)
                self.trace.finish(rid, "INTERRUPTED", str(exc)[:300], None, n - 1, tokens)
                raise
            tokens += rec.tokens
            self.trace.call(rid, rec)
            output = step.model_dump_json()
            action = step.action

            if action.tool == FINAL:
                problem = spec.check_final(action.answer, state) if spec.check_final else None
                if problem:
                    observe("REJECTED", output, f"Final answer not accepted: {problem}", step.thought, FINAL,
                            action.answer.model_dump(mode="json"), problem)
                    continue
                self.trace.step(rid, n, "FINAL", step.thought, FINAL, action.answer.model_dump(mode="json"))
                return end("COMPLETED", action.answer, None, n)

            args = action.args.model_dump(mode="json")
            key = f"{action.tool} {json.dumps(args, sort_keys=True)}"
            if key in seen:
                observe("REPEAT", output, "You already made this exact call; its result is above. Use another call "
                        "or finish.", step.thought, action.tool, args)
                continue
            seen.add(key)
            try:
                result = tools[action.tool].run(action.args, state)
                result = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
                observe("TOOL", output, result, step.thought, action.tool, args)
            except ToolError as exc:
                observe("TOOL", output, f"Error: {exc}", step.thought, action.tool, args, str(exc))

        answer = spec.fallback(state) if spec.fallback else None
        return end("FALLBACK" if answer is not None else "FAILED", answer, "step_limit", spec.max_steps)
