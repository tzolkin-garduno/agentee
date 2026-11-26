"""Benchmark of build step 6 (resolver with inline candidate profiles) on qwen_test (work plan §4.7).

Reference: the v0.1 resolver's decisions on the same extraction (results/qwen_test_step5_resolution_reference.json,
saved before `reset --from resolution`). Run after the re-resolution:
  ../.venv/bin/python tests/bench_step6.py [--out ../docs/agentee_v0_2/bench_step6.md]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from agentee import db
from agentee.config import load_settings

REF = Path(__file__).resolve().parents[1] / "results/qwen_test_step5_resolution_reference.json"
EXTRACTOR_SECONDS, CHUNKS, V01_TOTAL = 567, 50, 1071          # step 4 extraction (kept); v0.1 all stages


def key(r: dict) -> tuple:
    return r["decision"], (r["entity_name"] if r["decision"] == "SAME" else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = json.loads(REF.read_text())
    old = {(r["doc_id"], r["group_key"]): r for r in ref["decisions"]}
    s = load_settings("qwen_test")
    with db.connect(s) as c:
        new = {(r["doc_id"], r["group_key"]): r for r in c.execute(
            """SELECT d.doc_id, d.group_key, d.decision, d.rule, e.name AS entity_name FROM resolution_decisions d
               LEFT JOIN entities e USING (entity_id)""")}
        calls = {r["agent"]: r for r in c.execute(
            """SELECT agent, count(*) n, round(sum(latency_ms) / 1000.0) sec, round(avg(input_tokens)) i,
                      round(avg(output_tokens)) o FROM model_calls GROUP BY agent""")}
        runs = c.execute("""SELECT count(*) n, round(avg(steps), 2) steps, count(*) FILTER (WHERE status = 'FALLBACK') fb
                            FROM agent_runs WHERE agent = 'resolver'""").fetchone()
        tools = c.execute("""SELECT s.kind, coalesce(s.tool, '') tool, count(*) n FROM agent_steps s
                             JOIN agent_runs r USING (agent_run_id) WHERE r.agent = 'resolver' AND s.kind <> 'FINAL'
                             GROUP BY 1, 2""").fetchall()
        accepted = c.execute("SELECT count(*) n FROM relations WHERE status = 'ACCEPTED' AND duplicate_of IS NULL").fetchone()["n"]
    agent_old = {k for k, r in old.items() if r["rule"] == "agent"}
    agent_new = {k for k, r in new.items() if r["rule"] == "agent"}
    both = sorted(agent_old & agent_new)
    same = sum(key(old[k]) == key(new[k]) for k in both)
    all_both = sorted(set(old) & set(new))
    all_same = sum(key(old[k]) == key(new[k]) for k in all_both)
    res = calls.get("resolver", {"n": 0, "sec": 0})
    ver = calls["verifier"]
    total = EXTRACTOR_SECONDS + float(res["sec"]) + float(ver["sec"])
    rules = collections.Counter((r["rule"], r["decision"]) for r in new.values())
    L = ["# Build step 6: resolver with inline candidate profiles on qwen_test (same extraction as steps 4–5)", "",
         "| Measure | v0.1 resolver | v0.2 resolver | Target |", "|---|---:|---:|---|",
         f"| Calls per agent group | {ref['calls']['n'] / ref['runs']['n']:.2f} ({ref['calls']['n']} / {ref['runs']['n']}) | "
         f"{res['n'] / max(1, runs['n']):.2f} ({res['n']} / {runs['n']}) | ≤ 1.1 |",
         f"| Resolver model time | {ref['calls']['sec']} s | {res['sec']} s | |",
         f"| Mean new input tokens per call | {ref['calls']['i']} | {res.get('i')} | |",
         f"| Same agent decision (and same entity for SAME), groups decided by the agent in both | — | "
         f"{same} / {len(both)} | |",
         f"| Same decision, all groups | — | {all_same} / {len(all_both)} | |",
         f"| Model time, all stages v0.2 (extraction from step 4) | {V01_TOTAL} s ({V01_TOTAL / CHUNKS:.1f} s/chunk, v0.1) | "
         f"{total:.0f} s ({total / CHUNKS:.1f} s/chunk) | ≤ 15 s/chunk |", "",
         f"Resolver runs {runs['n']} (mean {runs['steps']} steps, {runs['fb']} fallback); other steps: "
         + (", ".join(f"{t['kind']} {t['tool']} {t['n']}".replace("  ", " ") for t in tools) or "none") + ".",
         f"Verifier this run: {ver['n']} calls, {ver['sec']} s. Accepted lead relations: {accepted}.",
         "Decisions by rule: " + ", ".join(f"{r}/{d} {n}" for (r, d), n in sorted(rules.items())) + "."]
    if both and same < len(both):
        L += ["", "Agent decisions that changed:"] + [
            f"- {k[1]}: {key(old[k])} → {key(new[k])}" for k in both if key(old[k]) != key(new[k])]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
