"""Build step 8 spike (work plan §4.8, C5): does grammar-constrained batched decoding raise throughput on this Mac?

Replays N real extractor first-step prompts of qwen_test (system text + JSON schema + task, exactly as the server gets
them) through: (a) the server's current path, one request at a time (mlx_lm.generate + prefix cache + llguidance),
and (b) mlx-lm's BatchGenerator with one llguidance matcher per sequence, each sequence starting from a copy of the
system-prompt prefix cache, at batch sizes 1, 2, 4, 8. Reports wall time, output tokens/s, validity of every output
against the step schema, and whether it equals the sequential output.
Loads its own copy of the model (~37 GB): run it with the model server stopped, or with enough free memory.
  HF_HUB_OFFLINE=1 ../.venv/bin/python tests/spike_step8.py [--n 16] [--max-tokens 4096] [--out ../docs/agentee_v0_2/bench_step8.md]
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from agentee import db
from agentee.agent import step_schema, system_prompt
from agentee.config import load_settings
from agentee.extract import make_specs, task_text
from agentee.llm_local import QwenEngine, _bounded, _closed, _walk
from agentee.queries import q


def prompts(s, n: int) -> list[tuple[str, str]]:
    """(system, user) of the first extractor step for the first n selected chunks of qwen_test, as LocalLLM sends."""
    spec, _ = make_specs(s)
    schema = step_schema(spec, s.harness_cfg["max_thought_chars"])
    system = system_prompt(spec) + "\n\nAnswer with one JSON object conforming to this JSON Schema:\n" + \
        json.dumps(schema.model_json_schema(), ensure_ascii=False)
    out = []
    with db.connect(s) as c:
        docs = [r["doc_id"] for r in c.execute(q("documents.list_by_date"))]
        for d in docs:
            doc = c.execute(q("documents.get"), {"doc_id": d}).fetchone()
            chunks = c.execute(q("chunks.of_document"), {"doc_id": d}).fetchall()
            sents = {}
            for x in c.execute(q("sentences.of_document"), {"doc_id": d}):
                sents.setdefault(x["chunk_id"], []).append(x)
            for ch in chunks:
                if ch["selected"] and len(out) < n:
                    out.append((system, task_text(doc, ch, sents[ch["chunk_id"]])))
    return out, schema


def make_constraint(engine, schema_json: dict):
    import llguidance
    import llguidance.mlx as llmx
    import llguidance.numpy as llnp

    grammar = llguidance.LLMatcher.grammar_from_json_schema(_walk(_walk(schema_json, _closed), _bounded),
                                                            defaults={"whitespace_flexible": True})
    matcher = llguidance.LLMatcher(engine._lltok, grammar)
    mask = llnp.allocate_token_bitmask(1, engine._lltok.vocab_size)
    seen = {"n": None}

    def constrain(tokens, logits):
        if seen["n"] is not None:
            for t in tokens[seen["n"]:].tolist():
                matcher.consume_token(t)
        seen["n"] = len(tokens)
        llnp.fill_next_token_bitmask(matcher, mask, 0)
        return llmx.apply_token_bitmask(logits, mask)
    return constrain, matcher


def run_sequential(engine, items, schema_json, max_tokens):
    outs, t0 = [], time.monotonic()
    for system, user in items:
        r = engine.generate(system, [{"role": "user", "content": user}], schema_json, max_tokens)
        outs.append(r["text"])
    return outs, time.monotonic() - t0


def run_batched(engine, items, schema_json, max_tokens, batch: int, prefill: int | None = None):
    from mlx_lm.generate import BatchGenerator

    tok = engine.tokenizer
    eos = [[t] for t in sorted(tok.eos_token_ids)]
    gen = BatchGenerator(engine.model, max_tokens=max_tokens, stop_tokens=eos, completion_batch_size=batch,
                         prefill_batch_size=prefill or batch)
    texts: dict[int, list[int]] = {}
    pending = list(enumerate(items))
    uid_of: dict[int, int] = {}
    t0 = time.monotonic()
    active = 0
    while pending or active:
        while pending and active < batch:                     # continuous batching: refill as sequences finish
            i, (system, user) = pending.pop(0)
            prompt = engine._render(system, [{"role": "user", "content": user}])
            n_cached, cache = engine._prefix_cache(system, prompt)
            constrain, _ = make_constraint(engine, schema_json)
            [uid] = gen.insert([prompt[n_cached:]], caches=[cache], logits_processors=[[constrain]],
                               all_tokens=[prompt[:n_cached]])
            uid_of[uid] = i
            texts[i] = []
            active += 1
        for r in gen.next_generated():
            i = uid_of[r.uid]
            if r.finish_reason != "stop" or r.token not in {t[0] for t in eos}:
                texts[i].append(r.token)
            if r.finish_reason is not None:
                active -= 1
    wall = time.monotonic() - t0
    gen.close()
    return [tok.decode(texts[i]) for i in range(len(items))], wall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--out")
    ap.add_argument("--dump", help="write every output text per path to this JSON file")
    a = ap.parse_args()
    dump = {}
    s = load_settings("qwen_test")
    items, schema = prompts(s, a.n)
    schema_json = schema.model_json_schema()
    engine = QwenEngine(s.agent_model("extractor")["repo"])
    engine._lock.acquire()                     # single-threaded here; _prefix_cache expects the lock held
    engine._lock.release()

    def valid(text):
        try:
            schema.model_validate_json(text)
            return True
        except Exception:
            return False

    rows = []
    run_sequential(engine, items[:1], schema_json, a.max_tokens)          # warm-up: loads kernels, fills the prefix cache
    ref, wall = run_sequential(engine, items, schema_json, a.max_tokens)
    dump["sequential"] = ref
    ntok = sum(len(engine.tokenizer.encode(t)) for t in ref)
    rows.append(("sequential (current server)", wall, ntok, sum(map(valid, ref)), len(ref)))
    for b in [int(x) for x in a.batches.split(",")]:
        outs, wall = run_batched(engine, items, schema_json, a.max_tokens, b)
        dump[f"batch{b}"] = outs
        n = sum(len(engine.tokenizer.encode(t)) for t in outs)
        rows.append((f"BatchGenerator, batch {b}", wall, n, sum(map(valid, outs)), sum(o == r for o, r in zip(outs, ref))))
    base = rows[0][1]
    L = [f"# Build step 8 spike: batched constrained decoding ({len(items)} extractor prompts of qwen_test, "
         f"Qwen3.5-35B-A3B-8bit, MLX)", "",
         "| Path | Wall time | Output tokens | Tokens/s | Speed-up | Valid outputs | Same output as sequential |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for name, wall, n, ok, same in rows:
        L.append(f"| {name} | {wall:.0f} s | {n} | {n / wall:.1f} | {base / wall:.2f}x | {ok}/{len(items)} | "
                 f"{same if name.startswith('Batch') else '—'}/{len(items)} |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.dump:
        Path(a.dump).write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
