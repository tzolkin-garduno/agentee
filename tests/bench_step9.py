"""Benchmark of build step 9 (stage workers) on qwen_test: end-to-end wall time of the last `run` and the per-document
timing it recorded (work plan §4.8, C6, C12). Run after a clean `cli --profile qwen_test run`:
  ../.venv/bin/python tests/bench_step9.py [--out ../docs/agentee_v0_2/bench_step9.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agentee import db
from agentee.config import load_settings

STEP8 = {"wall": 450, "accepted": 170}          # step 8: batched, extraction pass then documents one by one
SEQ = {"wall": 791, "accepted": 215}            # steps 4-7: sequential decoding, documents one by one
V01 = {"wall": 1071}                            # v0.1 on the same 50 chunks (model time; one request at a time)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    s = load_settings("qwen_test")
    with db.connect(s) as c:
        run = c.execute("""SELECT run_log_id, started_at, finished_at, extract(epoch FROM finished_at - started_at) AS wall
                           FROM run_log WHERE command = 'run' AND finished_at IS NOT NULL
                           ORDER BY run_log_id DESC LIMIT 1""").fetchone()
        rid = run["run_log_id"]
        st = c.execute("""SELECT stage, count(DISTINCT doc_id) docs, round(sum(wall_seconds)) busy,
                                 round(sum(model_seconds)) model, sum(n_calls) calls
                          FROM running_times WHERE run_log_id = %(r)s GROUP BY stage""", {"r": rid}).fetchall()
        unattributed = c.execute("""SELECT count(*) n FROM model_calls WHERE created_at >= %(t)s
                                    AND (doc_id IS NULL OR stage IS NULL OR work_item_id IS NULL)""",
                                 {"t": run["started_at"]}).fetchone()["n"]
        active = c.execute("""SELECT agent, round(avg((params->>'batch_active')::int), 2) a, count(*) n FROM model_calls
                              WHERE created_at >= %(t)s GROUP BY agent""", {"t": run["started_at"]}).fetchall()
        accepted = c.execute("SELECT count(*) n FROM relations WHERE status = 'ACCEPTED' AND duplicate_of IS NULL").fetchone()["n"]
        chunks = c.execute("SELECT count(*) n FROM chunks WHERE selected").fetchone()["n"]
        status = c.execute("SELECT status, count(*) n FROM documents GROUP BY 1").fetchall()
    wall = float(run["wall"])
    L = [f"# Build step 9: stage workers on qwen_test ({chunks} chunks), run_log {rid}", "",
         "| Run | Wall time, all stages | s/chunk | Accepted lead relations |", "|---|---:|---:|---:|",
         f"| v0.1 (model time, one request at a time) | {V01['wall']} s | {V01['wall'] / chunks:.1f} | 139 |",
         f"| v0.2 steps 4–7, sequential decoding | {SEQ['wall']} s | {SEQ['wall'] / chunks:.1f} | {SEQ['accepted']} |",
         f"| v0.2 step 8, batched, stages one document at a time | {STEP8['wall']} s | {STEP8['wall'] / chunks:.1f} | "
         f"{STEP8['accepted']} |",
         f"| v0.2 step 9, batched, stage workers | {wall:.0f} s | {wall / chunks:.1f} | {accepted} |", "",
         "Per stage (this run): " + "; ".join(
             f"{r['stage']} {r['docs']} docs, work-item time {r['busy']} s, model time {r['model']} s, {r['calls']} calls"
             for r in sorted(st, key=lambda r: ["EXTRACTED", "RESOLVED", "VERIFIED", "COMMITTED"].index(r["stage"])
                             if r["stage"] in ("EXTRACTED", "RESOLVED", "VERIFIED", "COMMITTED") else 9)) + ".",
         f"Model calls without document, stage or work item: {unattributed}.",
         "Mean sequences decoding together when a call was admitted: "
         + ", ".join(f"{r['agent']} {r['a']} ({r['n']} calls)" for r in active) + ".",
         "Documents: " + ", ".join(f"{r['status']} {r['n']}" for r in status) + "."]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
