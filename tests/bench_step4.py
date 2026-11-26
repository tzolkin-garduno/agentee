"""Benchmark of build step 4 (extractor v0.2) on qwen_test against v0.1 on the same 50 chunks (work plan §4.5).

Run after `cli --profile qwen_test run`:  ../.venv/bin/python tests/bench_step4.py [--out ../docs/agentee_v0_2/bench_step4.md]
v0.1 figures come from legacy/agentee/v0.1_deprecated/exports/ (step 0) and the qwen_test running times measured then.
Not a pytest test (it needs the real run).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

from agentee import db
from agentee.config import load_settings
from agentee.text import norm_name

EXPORT = Path(__file__).resolve().parents[2] / "legacy/agentee/v0.1_deprecated/exports"
V01 = {"extractor_calls": 71, "extractor_runs": 50, "extractor_rejected": 19, "extractor_out_tokens_avg": 925,
       "extractor_seconds": 714, "verifier_seconds": 342, "resolver_seconds": 15, "verifier_calls": 180}


def v01_edges() -> tuple[set, dict]:
    ext = {r["chunk_id"]: r for r in map(json.loads, gzip.open(EXPORT / "extraction_qwen_test.jsonl.gz", "rt"))}
    edges, per_pred = set(), collections.Counter()
    for cid, r in ext.items():
        text = {m["mention_id"]: (m["layer"], m["text"]) for m in r["mentions"]}
        for x in r["relations"]:
            if x["status"] == "ACCEPTED" and not x["duplicate_of"]:
                (sl, st), (ol, ot) = text[x["subj_mention"]], text[x["obj_mention"]]
                edges.add((cid, x["predicate"], norm_name(st, sl), norm_name(ot, ol)))
                per_pred[x["predicate"]] += 1
    return edges, per_pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    s = load_settings("qwen_test")
    with db.connect(s) as c:
        one = lambda sql: c.execute(sql).fetchone()
        calls = one("""SELECT count(*) n, round(avg(output_tokens)) o, round(avg(input_tokens)) i, round(avg(cache_read)) cr,
                              round(sum(latency_ms) / 1000.0) sec FROM model_calls WHERE agent = 'extractor'""")
        runs = one("""SELECT count(*) FILTER (WHERE task_key NOT LIKE '%%#patch') main,
                             count(*) FILTER (WHERE task_key LIKE '%%#patch') patch,
                             count(*) FILTER (WHERE status <> 'COMPLETED') not_completed,
                             round(avg(steps) FILTER (WHERE task_key NOT LIKE '%%#patch'), 2) steps
                      FROM agent_runs WHERE agent = 'extractor'""")
        invalid = one("SELECT count(*) n FROM agent_steps s JOIN agent_runs r USING (agent_run_id) "
                      "WHERE r.agent = 'extractor' AND s.kind = 'INVALID'")["n"]
        neighbor = one("SELECT count(*) n FROM agent_steps s JOIN agent_runs r USING (agent_run_id) "
                       "WHERE r.agent = 'extractor' AND s.tool = 'read_neighbor'")["n"]
        other = {r["agent"]: r for r in c.execute("""SELECT agent, count(*) n, round(sum(latency_ms) / 1000.0) sec
                                                    FROM model_calls GROUP BY agent""")}
        stages = {r["stage"]: r for r in c.execute("""SELECT stage, round(sum(wall_seconds)) wall,
                                                     round(sum(model_seconds)) model FROM running_times GROUP BY stage""")}
        repairs = c.execute("SELECT kind, count(*) n FROM extraction_repairs GROUP BY 1 ORDER BY 2 DESC").fetchall()
        rel = c.execute("""SELECT r.chunk_id, r.predicate, ms.layer sl, ms.text st, mo.layer ol, mo.text ot FROM relations r
                           JOIN mentions ms ON ms.mention_id = r.subj_mention JOIN mentions mo ON mo.mention_id = r.obj_mention
                           WHERE r.status = 'ACCEPTED' AND r.duplicate_of IS NULL""").fetchall()
        status = c.execute("SELECT status, coalesce(reject_reason, flag_reason, '') why, count(*) n FROM relations "
                           "GROUP BY 1, 2 ORDER BY 3 DESC").fetchall()
        counts = one("""SELECT (SELECT count(*) FROM chunks WHERE selected) chunks, (SELECT count(*) FROM mentions) mentions,
                               (SELECT count(*) FROM relations) relations""")
    v2 = {(r["chunk_id"], r["predicate"], norm_name(r["st"], r["sl"]), norm_name(r["ot"], r["ol"])) for r in rel}
    v1, v1_pred = v01_edges()
    v2_pred = collections.Counter(r["predicate"] for r in rel)
    n = counts["chunks"]
    retry_v1 = V01["extractor_rejected"] / V01["extractor_runs"]
    retry_v2 = (runs["patch"] + invalid) / max(1, runs["main"])
    out_cut = 1 - calls["o"] / V01["extractor_out_tokens_avg"]
    ext_sec = float(other["extractor"]["sec"])
    total_v1 = V01["extractor_seconds"] + V01["resolver_seconds"] + V01["verifier_seconds"]
    total_v2 = sum(float(x["sec"]) for x in other.values())
    L = ["# Build step 4: extractor v0.2 on qwen_test (50 chunks, same as v0.1)", "",
         "| Measure | v0.1 | v0.2 | Target |", "|---|---:|---:|---|",
         f"| Extractor answers needing a second model answer (v0.1 rejected-and-resubmitted, v0.2 patch + unusable) | "
         f"{V01['extractor_rejected']} / {V01['extractor_runs']} ({retry_v1:.0%}) | {runs['patch'] + invalid} / {runs['main']} "
         f"({retry_v2:.0%}) | < 10% |",
         f"| Output tokens per extractor call (mean) | {V01['extractor_out_tokens_avg']} | {int(calls['o'])} "
         f"({out_cut:+.0%} vs v0.1 → {-out_cut:.0%} cut) | −25% or better |",
         f"| Extractor calls | {V01['extractor_calls']} | {calls['n']} | |",
         f"| Extractor model time | {V01['extractor_seconds']} s ({V01['extractor_seconds'] / n:.1f} s/chunk) | "
         f"{ext_sec:.0f} s ({ext_sec / n:.1f} s/chunk) | |",
         f"| Accepted relations (lead) | {len(v1)} ({len(v1) / n:.2f}/chunk) | {len(v2)} ({len(v2) / n:.2f}/chunk) | "
         f"not lower than v0.1 |",
         f"| Model time, all stages (resolver and verifier still v0.1) | {total_v1} s ({total_v1 / n:.1f} s/chunk) | "
         f"{total_v2:.0f} s ({total_v2 / n:.1f} s/chunk) | ≤ 15 s/chunk after steps 4–6 |", "",
         f"Accepted per predicate: v0.1 {dict(v1_pred)}; v0.2 {dict(v2_pred)}.",
         f"Overlap of accepted edges (same chunk, predicate, normalised endpoint names): {len(v1 & v2)} in both, "
         f"{len(v1 - v2)} only v0.1, {len(v2 - v1)} only v0.2.",
         f"Extractor runs: {runs['main']} main (mean {runs['steps']} steps), {runs['patch']} patch, "
         f"{runs['not_completed']} not completed; read_neighbor {neighbor} times; unusable outputs {invalid}.",
         f"Mean extractor input: {int(calls['i'])} new tokens + {int(calls['cr'])} cached.",
         f"Mentions {counts['mentions']}, relations {counts['relations']}.", "",
         "Repairs and drops: " + ", ".join(f"{r['kind']} {r['n']}" for r in repairs) + ".", "",
         "Relations by status: " + ", ".join(f"{r['status']}{'/' + r['why'] if r['why'] else ''} {r['n']}"
                                             for r in status) + ".", "",
         "Stage times (wall / model, s): " + ", ".join(f"{k} {v['wall']}/{v['model']}" for k, v in stages.items()) + "."]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
