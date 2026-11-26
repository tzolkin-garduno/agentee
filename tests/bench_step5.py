"""Benchmark of build step 5 (batched verifier) on qwen_test (work plan §4.6).

Reference: the v0.1 per-relation verifier's verdicts on the same relations (results/qwen_test_step4_verifier_reference.json,
saved before `reset --from relations`). Run after the re-verification:
  ../.venv/bin/python tests/bench_step5.py [--out ../docs/agentee_v0_2/bench_step5.md]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from agentee import db
from agentee.config import load_settings

REF = Path(__file__).resolve().parents[1] / "results/qwen_test_step4_verifier_reference.json"
STEP4 = {"extractor_seconds": 567, "resolver_seconds": 40, "chunks": 50}


def kappa(pairs) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa = collections.Counter(a for a, _ in pairs)
    pb = collections.Counter(b for _, b in pairs)
    pe = sum(pa[k] * pb[k] for k in set(pa) | set(pb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = json.loads(REF.read_text())
    old = {r["relation_id"]: r for r in ref["verdicts"]}
    s = load_settings("qwen_test")
    with db.connect(s) as c:
        new = {r["relation_id"]: r for r in c.execute(
            "SELECT v.relation_id, v.verdict, r.flag_reason, r.quote_chunk FROM verification_decisions v "
            "JOIN relations r USING (relation_id)")}
        calls = c.execute("""SELECT count(*) n, round(sum(latency_ms) / 1000.0) sec, round(avg(output_tokens)) o,
                                    round(avg(input_tokens)) i, round(avg(cache_read)) cr
                             FROM model_calls WHERE agent = 'verifier'""").fetchone()
        runs = c.execute("""SELECT count(*) n, count(*) FILTER (WHERE status = 'FALLBACK') fb,
                                   count(*) FILTER (WHERE status NOT IN ('COMPLETED', 'FALLBACK')) bad,
                                   round(avg(steps), 2) steps FROM agent_runs WHERE agent = 'verifier'""").fetchone()
        sent_back = c.execute("SELECT count(*) n FROM agent_steps s JOIN agent_runs r USING (agent_run_id) "
                              "WHERE r.agent = 'verifier' AND s.kind = 'REJECTED'").fetchone()["n"]
        tools = c.execute("SELECT s.tool, count(*) n FROM agent_steps s JOIN agent_runs r USING (agent_run_id) "
                          "WHERE r.agent = 'verifier' AND s.kind = 'TOOL' GROUP BY 1").fetchall()
        accepted = c.execute("SELECT count(*) n FROM relations WHERE status = 'ACCEPTED' AND duplicate_of IS NULL").fetchone()["n"]
    both = sorted(set(old) & set(new))
    pairs = [(old[k]["verdict"], new[k]["verdict"]) for k in both]
    agree = sum(x == y for x, y in pairs) / len(pairs)
    conf = collections.Counter(pairs)
    by_flag = collections.defaultdict(list)
    for k in both:
        by_flag[new[k]["flag_reason"]].append(old[k]["verdict"] == new[k]["verdict"])
    chunks = len({r["quote_chunk"] for r in new.values()})
    v_sec, v1_sec = float(calls["sec"]), float(ref["calls"]["sec"])
    total = STEP4["extractor_seconds"] + STEP4["resolver_seconds"] + v_sec
    total4 = STEP4["extractor_seconds"] + STEP4["resolver_seconds"] + v1_sec
    n = STEP4["chunks"]
    L = ["# Build step 5: batched verifier on qwen_test (same relations as step 4)", "",
         "| Measure | Per-relation verifier (v0.1) | Batched verifier (v0.2) | Target |", "|---|---:|---:|---|",
         f"| Verdict agreement on the same {len(both)} relations | — | {agree:.1%} (κ = {kappa(pairs):.2f}) | ≥ 90% |",
         f"| Calls per chunk with flagged relations ({chunks} chunks) | {ref['calls']['n'] / chunks:.2f} | "
         f"{calls['n'] / chunks:.2f} | ≤ 1.2 |",
         f"| Verifier calls | {ref['calls']['n']} | {calls['n']} | |",
         f"| Verifier model time | {v1_sec:.0f} s | {v_sec:.0f} s ({1 - v_sec / v1_sec:.0%} less) | |",
         f"| Output / new input tokens per call (mean) | {ref['calls']['o']} / {ref['calls']['i']} | {calls['o']} / {calls['i']} | |",
         f"| Model time, all stages (extractor v0.2, resolver v0.1) | {total4:.0f} s ({total4 / n:.1f} s/chunk) | "
         f"{total:.0f} s ({total / n:.1f} s/chunk) | ≤ 15 s/chunk after step 6 |", "",
         "Verdicts (per-relation → batched): " + ", ".join(f"{x}→{y} {k}" for (x, y), k in sorted(conf.items())) + ".",
         "Agreement per flag: " + ", ".join(f"{f} {sum(v) / len(v):.0%} of {len(v)}" for f, v in sorted(by_flag.items())) + ".",
         f"Verifier runs {runs['n']} (mean {runs['steps']} steps), {runs['fb']} fallback, {runs['bad']} failed; "
         f"answers sent back by the label guard {sent_back}; tools: "
         + (", ".join(f"{t['tool']} {t['n']}" for t in tools) or "none") + ".",
         f"Accepted lead relations after commit: {accepted} (step 4: 243)."]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
