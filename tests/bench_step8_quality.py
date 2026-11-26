"""Build step 8, quality check of batched decoding on the whole of qwen_test (user's decision: keep, check quality).

Compares the run made with the batched server (batch_size 4, 4 requests in flight, extraction across documents) with
the sequential run of steps 4-7 (results/qwen_test_sequential_reference.json; extraction wall time 569 s from step 4).
  ../.venv/bin/python tests/bench_step8_quality.py [--out ../docs/agentee_v0_2/bench_step8_quality.md]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from agentee import db
from agentee.config import load_settings
from agentee.text import norm_name

REF = Path(__file__).resolve().parents[1] / "results/qwen_test_sequential_reference.json"
SEQ_EXTRACTION_WALL = 569      # step 4, sequential server, one document at a time


def edges(rels: list[dict]) -> set:
    return {(r["chunk_id"], r["predicate"], norm_name(r["subj_text"], r["subj_layer"]),
             norm_name(r["obj_text"], r["obj_layer"]))
            for r in rels if r["status"] == "ACCEPTED" and not r["duplicate_of"]}


def summary(m: list, rels: list) -> dict:
    flagged = [r for r in rels if r["verdict"]]
    return {"mentions": len(m), "relations": len(rels), "accepted": len(edges(rels)),
            "by_pred": collections.Counter(r["predicate"] for r in rels if r["status"] == "ACCEPTED" and not r["duplicate_of"]),
            "verifier_reject": sum(r["verdict"] == "REJECT" for r in flagged) / max(1, len(flagged)),
            "chunks_with_relation": len({r["chunk_id"] for r in rels})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = json.loads(REF.read_text())
    s = load_settings("qwen_test")
    with db.connect(s) as c:
        m = c.execute("SELECT chunk_id, mention_id, text FROM mentions").fetchall()
        rels = c.execute("""SELECT r.chunk_id, r.relation_id, r.predicate, ms.text subj_text, ms.layer subj_layer,
                                   mo.text obj_text, mo.layer obj_layer, r.status, r.duplicate_of, v.verdict
                            FROM relations r JOIN mentions ms ON ms.mention_id = r.subj_mention
                            JOIN mentions mo ON mo.mention_id = r.obj_mention
                            LEFT JOIN verification_decisions v USING (relation_id)""").fetchall()
        calls = {r["agent"]: r for r in c.execute(
            """SELECT agent, count(*) n, round(sum(latency_ms) / 1000.0) sec, sum(output_tokens) o FROM model_calls
               GROUP BY agent""")}
        active = c.execute("""SELECT (params->>'batch_active')::int AS a, count(*) n FROM model_calls
                              WHERE agent = 'extractor' GROUP BY 1 ORDER BY 1""").fetchall()
        wall = c.execute("""SELECT wall_seconds FROM running_times WHERE doc_id = '(all)' AND stage = 'EXTRACTED'
                            ORDER BY id DESC LIMIT 1""").fetchone()
        stage_wall = {r["stage"]: r["w"] for r in c.execute(
            """SELECT stage, round(sum(wall_seconds)) w FROM running_times WHERE run_log_id =
               (SELECT max(run_log_id) FROM run_log WHERE command = 'run') GROUP BY stage""")}
        repairs = c.execute("SELECT kind, count(*) n FROM extraction_repairs GROUP BY 1 ORDER BY 2 DESC").fetchall()
    old, new = summary(ref["mentions"], ref["relations"]), summary(m, rels)
    eo, en = edges(ref["relations"]), edges(rels)
    oc = {x["agent"]: x for x in ref["calls"]}
    ext_wall = float(wall["wall_seconds"]) if wall else float("nan")
    seq_total = SEQ_EXTRACTION_WALL + float(oc["resolver"]["sec"]) + float(oc["verifier"]["sec"])
    new_total = ext_wall + sum(float(v) for k, v in stage_wall.items() if k != "EXTRACTED")
    L = ["# Build step 8: batched decoding on the whole of qwen_test (50 chunks) vs sequential", "",
         "| Measure | Sequential (steps 4–7) | Batched (batch 4, 4 in flight) |", "|---|---:|---:|",
         f"| Extraction wall time | {SEQ_EXTRACTION_WALL} s ({SEQ_EXTRACTION_WALL / 50:.1f} s/chunk) | "
         f"{ext_wall:.0f} s ({ext_wall / 50:.1f} s/chunk) |",
         f"| Wall time, all stages | ≈ {seq_total:.0f} s ({seq_total / 50:.1f} s/chunk) | ≈ {new_total:.0f} s "
         f"({new_total / 50:.1f} s/chunk) |",
         f"| Extractor calls / output tokens | {oc['extractor']['n']} / {oc['extractor']['o']} | "
         f"{calls['extractor']['n']} / {calls['extractor']['o']} |",
         f"| Mentions | {old['mentions']} | {new['mentions']} ({new['mentions'] / old['mentions'] - 1:+.0%}) |",
         f"| Relations (drafts) | {old['relations']} | {new['relations']} ({new['relations'] / old['relations'] - 1:+.0%}) |",
         f"| Chunks with at least one relation | {old['chunks_with_relation']} | {new['chunks_with_relation']} |",
         f"| Accepted lead relations | {old['accepted']} | {new['accepted']} ({new['accepted'] / old['accepted'] - 1:+.0%}) |",
         f"| Verifier rejection rate | {old['verifier_reject']:.0%} | {new['verifier_reject']:.0%} |", "",
         f"Accepted per predicate: sequential {dict(old['by_pred'])}; batched {dict(new['by_pred'])}.",
         f"Accepted edges (chunk, predicate, normalised names): {len(eo & en)} in both, {len(eo - en)} only sequential, "
         f"{len(en - eo)} only batched (Jaccard {len(eo & en) / max(1, len(eo | en)):.2f}).",
         "Sequences decoding together when an extractor call was admitted: "
         + ", ".join(f"{r['a']}: {r['n']}" for r in active) + ".",
         f"Stage wall times this run (s): EXTRACTED pass {ext_wall:.0f}, "
         + ", ".join(f"{k} {v}" for k, v in stage_wall.items() if k != "EXTRACTED") + ".",
         "Repairs: " + ", ".join(f"{r['kind']} {r['n']}" for r in repairs) + "."]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
