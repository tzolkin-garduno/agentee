"""Local Qwen server on Apple MLX (run: python -m agentee.llm_local [--profile p] [--model-id id]).

Grammar-constrained decoding (llguidance) makes every output valid JSON for the requested schema.
Decoding is greedy and Qwen's thinking mode is off. Adapted from the old backend (ee_kg/llm/local.py).

Prompt-prefix cache: the system prompt (ontology, rules, output schema; about 7k tokens) is the same for every call
of an agent. Its key/value state is computed once per distinct system prompt and kept (LRU, `PREFIX_SLOTS` entries);
each request starts from a copy of it and only processes its own messages. Qwen3.5 mixes linear-attention layers
whose state cannot be trimmed, so the cached prefix ends before the first user message and is copied, not trimmed.
"""
from __future__ import annotations

import argparse
import collections
import copy
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

MAX_STRING_CHARS = 1500
PREFIX_SLOTS = 6
PREFILL_STEP = 2048


def _walk(node, fn):
    if isinstance(node, list):
        return [_walk(v, fn) for v in node]
    if not isinstance(node, dict):
        return node
    return fn({k: _walk(v, fn) for k, v in node.items()})


def _closed(n: dict) -> dict:
    if n.get("type") == "object" or "properties" in n:
        n["additionalProperties"] = False
    return n


def _bounded(n: dict) -> dict:
    if n.get("type") == "string" and "enum" not in n and "const" not in n:
        n["maxLength"] = min(n.get("maxLength", MAX_STRING_CHARS), MAX_STRING_CHARS)
    return n


class QwenEngine:
    def __init__(self, repo: str):
        import llguidance.hf
        from huggingface_hub import snapshot_download
        from mlx_lm import load

        path = snapshot_download(repo, local_files_only=True)
        self.label = f"{repo}@{Path(path).name[:12]}"
        self.model, self.tokenizer = load(path)
        self._lltok = llguidance.hf.from_tokenizer(self.tokenizer._tokenizer)
        self._lock = threading.Lock()
        self._prefix: collections.OrderedDict[str, tuple[list[int], list]] = collections.OrderedDict()

    def _render(self, system: str, messages: list[dict]) -> list[int]:
        return list(self.tokenizer.apply_chat_template([{"role": "system", "content": system}, *messages],
                                                       add_generation_prompt=True, enable_thinking=False))

    def _prefix_cache(self, system: str, prompt: list[int]) -> tuple[int, list | None]:
        """Return (n cached tokens, a fresh copy of their cache). Call with the lock held."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        hit = self._prefix.get(system)
        if hit is None:
            # The system part is the common prefix of two renderings that differ only in the user message.
            other = self._render(system, [{"role": "user", "content": "\u2400"}])
            n = 0
            while n < min(len(prompt), len(other)) and prompt[n] == other[n]:
                n += 1
            toks = prompt[:n]
            cache = make_prompt_cache(self.model)
            for i in range(0, len(toks), PREFILL_STEP):
                self.model(mx.array(toks[i:i + PREFILL_STEP])[None], cache=cache)
                mx.eval([c.state for c in cache])
            hit = (toks, cache)
            self._prefix[system] = hit
            while len(self._prefix) > PREFIX_SLOTS:
                self._prefix.popitem(last=False)
        self._prefix.move_to_end(system)
        toks, cache = hit
        if len(toks) < 2 or len(prompt) <= len(toks) or prompt[:len(toks)] != toks:
            return 0, None
        return len(toks), copy.deepcopy(cache)

    def constraint(self, schema: dict):
        """(logits processor, matcher): grammar-constrained decoding of one sequence against a JSON schema."""
        import llguidance
        import llguidance.mlx as llmx
        import llguidance.numpy as llnp

        grammar = llguidance.LLMatcher.grammar_from_json_schema(_walk(_walk(schema, _closed), _bounded),
                                                                defaults={"whitespace_flexible": True})
        matcher = llguidance.LLMatcher(self._lltok, grammar)
        if matcher.is_error():
            raise ValueError(f"schema not supported: {matcher.get_error()}")
        mask = llnp.allocate_token_bitmask(1, self._lltok.vocab_size)
        seen: dict[str, int | None] = {"n": None}

        def constrain(tokens, logits):
            if seen["n"] is not None:
                for t in tokens[seen["n"]:].tolist():
                    matcher.consume_token(t)
            seen["n"] = len(tokens)
            llnp.fill_next_token_bitmask(matcher, mask, 0)
            return llmx.apply_token_bitmask(logits, mask)
        return constrain, matcher

    def generate(self, system: str, messages: list[dict], schema: dict, max_tokens: int,
                 use_cache: bool = True) -> dict:
        """One request at a time (batch_size 1): exactly reproducible greedy decoding."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        constrain, matcher = self.constraint(schema)
        prompt = self._render(system, messages)
        with self._lock:
            t0 = time.monotonic()
            n_cached, cache = self._prefix_cache(system, prompt) if use_cache else (0, None)
            text = generate(self.model, self.tokenizer, prompt[n_cached:], max_tokens=max_tokens, prompt_cache=cache,
                            sampler=make_sampler(temp=0.0), logits_processors=[constrain])
            latency = int((time.monotonic() - t0) * 1000)
        return {"text": text, "complete": matcher.is_accepting(), "input_tokens": len(prompt) - n_cached,
                "cache_read": n_cached, "output_tokens": len(self.tokenizer.encode(text)), "latency_ms": latency,
                "model": self.label, "batch_size": 1, "batch_active": 1}


class _Job:
    def __init__(self, system, messages, schema, max_tokens, use_cache):
        self.args = (system, messages, schema, max_tokens, use_cache)
        self.done = threading.Event()
        self.result: dict | None = None
        self.error: Exception | None = None
        self.tokens: list[int] = []


class BatchedEngine:
    """Continuous batching (work plan C5, build step 8): up to `batch_size` sequences decoded together by mlx-lm's
    BatchGenerator, each with its own llguidance matcher and starting from a copy of its system-prompt prefix cache.
    One worker thread owns the model; requests wait in a queue and join the batch as slots free up.
    Greedy, but not reproducible chunk by chunk: an answer depends on the sequences that share its batch
    (bench_step8.md). Each response reports batch_size and batch_active (sequences decoding when it was admitted)."""

    def __init__(self, engine: QwenEngine, batch_size: int):
        import queue

        self.engine = engine
        self.label = engine.label
        self.batch_size = batch_size
        self._queue: "queue.Queue[_Job]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="batched-decoding", daemon=True)
        self._thread.start()

    def generate(self, system: str, messages: list[dict], schema: dict, max_tokens: int,
                 use_cache: bool = True) -> dict:
        job = _Job(system, messages, schema, max_tokens, use_cache)
        self._queue.put(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def _admit(self, gen, job: _Job, active: dict, eos: set) -> None:
        system, messages, schema, max_tokens, use_cache = job.args
        e = self.engine
        try:
            constrain, matcher = e.constraint(schema)
        except ValueError as exc:
            job.error = exc
            job.done.set()
            return
        prompt = e._render(system, messages)
        n_cached, cache = e._prefix_cache(system, prompt) if use_cache else (0, None)
        [uid] = gen.insert([prompt[n_cached:]], max_tokens=[max_tokens], caches=[cache],
                           logits_processors=[[constrain]], all_tokens=[prompt[:n_cached]])
        job.meta = {"t0": time.monotonic(), "matcher": matcher, "input_tokens": len(prompt) - n_cached,
                    "cache_read": n_cached, "batch_active": len(active) + 1}
        active[uid] = job

    def _generator(self, eos: set):
        """Prompts are read (prefilled) one at a time and only decoding is batched: prefilling prompts of unequal
        length together pads them, and with Qwen3.5's recurrent layers that changed answers far more (and shortened
        them) than batching the decoding does (bench_step8.md, padding diagnostic)."""
        from mlx_lm.generate import BatchGenerator

        return BatchGenerator(self.engine.model, max_tokens=8192, stop_tokens=[[t] for t in sorted(eos)],
                              completion_batch_size=self.batch_size, prefill_batch_size=1)

    def _loop(self) -> None:
        import queue

        e = self.engine
        eos = set(e.tokenizer.eos_token_ids)
        gen = self._generator(eos)
        active: dict[int, _Job] = {}
        while True:
            try:
                block = not active
                while len(active) < self.batch_size:
                    job = self._queue.get(block=block)
                    block = False
                    with e._lock:
                        self._admit(gen, job, active, eos)
            except queue.Empty:
                pass
            if not active:
                continue
            try:
                responses = gen.next_generated()
            except Exception as exc:                        # fail every active request; keep serving
                for job in active.values():
                    job.error = exc
                    job.done.set()
                active.clear()
                gen.close()
                gen = self._generator(eos)
                continue
            for r in responses:
                job = active.get(r.uid)
                if job is None:
                    continue
                if not (r.finish_reason == "stop" and r.token in eos):
                    job.tokens.append(r.token)
                if r.finish_reason is not None:
                    m = job.meta
                    text = e.tokenizer.decode(job.tokens)
                    job.result = {"text": text, "complete": m["matcher"].is_accepting(),
                                  "input_tokens": m["input_tokens"], "cache_read": m["cache_read"],
                                  "output_tokens": len(job.tokens),
                                  "latency_ms": int((time.monotonic() - m["t0"]) * 1000), "model": self.label,
                                  "batch_size": self.batch_size, "batch_active": m["batch_active"]}
                    del active[r.uid]
                    job.done.set()


class GenerateRequest(BaseModel):
    system: str
    messages: list[dict[str, str]]
    json_schema: dict[str, Any]
    max_tokens: int = 8192
    use_cache: bool = True


def main() -> None:
    import uvicorn
    from fastapi import FastAPI, HTTPException

    from agentee.config import load_settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--profile", default="qwen_full")
    ap.add_argument("--model-id", default=None, help="a local_mlx model of the config (default: the profile's extractor model)")
    a = ap.parse_args()
    s = load_settings(a.profile, a.config)
    cfg = s.model(a.model_id) if a.model_id else s.agent_model("extractor")
    if cfg["provider"] != "local_mlx":
        raise SystemExit(f"model {cfg['model_id']} is not a local_mlx model")
    batch_size = int(cfg.get("batch_size", 1))
    engine = QwenEngine(cfg["repo"])
    if batch_size > 1:
        engine = BatchedEngine(engine, batch_size)
    app = FastAPI()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": engine.label, "batch_size": batch_size}

    @app.post("/generate")
    def gen(req: GenerateRequest) -> dict:
        try:
            return engine.generate(req.system, req.messages, req.json_schema, req.max_tokens, req.use_cache)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    print(f"Serving {engine.label} on http://{cfg['host']}:{cfg['port']} (batch_size {batch_size})", flush=True)
    uvicorn.run(app, host=cfg["host"], port=cfg["port"], log_level="warning")


if __name__ == "__main__":
    main()
