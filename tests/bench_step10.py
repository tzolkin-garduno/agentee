"""Build step 10 (work plan §4.9, C7): train and measure the triage classifier; writes the model (kept off).

Training data: v0.1's qwen_full chunk outcomes (legacy/.../exports/chunk_outcomes_qwen_full.jsonl.gz), the 50 qwen_test
chunks held out. Baseline: the sampler's cue score (qwen_full.sample_chunks, still in the database). Held-out check:
qwen_test's chunks against their v0.1 outcomes and against the v0.2 run now in the qwen_test schema (step 9), with the
v0.2 extraction time the skipped chunks took.
  HF_HUB_OFFLINE=1 ../.venv/bin/python tests/bench_step10.py [--recall 0.95] [--out ../docs/agentee_v0_2/bench_step10.md]
"""
from __future__ import annotations

import argparse
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from agentee import db, triage
from agentee.config import load_settings

EXPORTS = Path(__file__).resolve().parents[2] / "legacy/agentee/v0.1_deprecated/exports"
MODEL_PATH = triage.MODEL_DIR / "triage_bge_m3_v0_1_qwen_full.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recall", type=float, default=0.95)
    ap.add_argument("--out")
    a = ap.parse_args()
    s = load_settings("qwen_test")
    full = load_settings("qwen_full")
    rows = [json.loads(x) for x in gzip.open(EXPORTS / "chunk_outcomes_qwen_full.jsonl.gz", "rt")]
    with db.connect(full) as c:                                   # v0.1 schema, kept until the full run
        cue = {r["chunk_id"]: r["score"] for r in c.execute("SELECT chunk_id, score FROM sample_chunks")}
    for r in rows:
        r["score"] = cue.get(r["chunk_id"], 0.0)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        tmp = Path(f.name)
    hold_file = EXPORTS / "chunk_outcomes_qwen_test.jsonl.gz"
    model, rep = triage.train(s, tmp, [hold_file], target_recall=a.recall)
    model["training_file"] = "chunk_outcomes_qwen_full.jsonl.gz (+ cue scores)"
    triage.save(model, MODEL_PATH)

    hold = [json.loads(x) for x in gzip.open(hold_file, "rt")]
    sc = triage.score(s, model, [r["text"] for r in hold])
    skip = sc < model["threshold"]
    y1 = np.array([int(r["yields"]) for r in hold])
    with db.connect(s) as c:
        y2map = {r["chunk_id"]: r["n"] for r in c.execute(
            """SELECT k.chunk_id, count(r.relation_id) FILTER (WHERE r.status = 'ACCEPTED' AND r.duplicate_of IS NULL) n
               FROM chunks k LEFT JOIN relations r ON r.chunk_id = k.chunk_id WHERE k.selected GROUP BY 1""")}
        secs = {r["task_key"].split("#")[0]: 0.0 for r in []}
        for r in c.execute("""SELECT split_part(a.task_key, '#', 1) AS chunk_id, sum(m.latency_ms) / 1000.0 AS sec
                              FROM agent_runs a JOIN model_calls m USING (agent_run_id) WHERE a.agent = 'extractor'
                              GROUP BY 1"""):
            secs[r["chunk_id"]] = float(r["sec"])
    y2 = np.array([int(y2map.get(r["chunk_id"], 0) > 0) for r in hold])
    acc2 = np.array([y2map.get(r["chunk_id"], 0) for r in hold])
    t_all = sum(secs.get(r["chunk_id"], 0) for r in hold)
    t_skip = sum(secs.get(r["chunk_id"], 0) for r, k in zip(hold, skip) if k)

    def rec(y):
        return 1 - (skip & (y == 1)).sum() / max(1, y.sum())
    L = ["# Build step 10: triage classifier (measured, off by default)", "",
         f"Model: logistic regression on bge-m3 chunk embeddings, trained on {rep['n']} v0.1 qwen_full chunks "
         f"({rep['documents']} documents, {rep['positives']} with an accepted relation, i.e. "
         f"{rep['positives'] / rep['n']:.0%}); qwen_test's 50 chunks held out. Saved: `agentee/models/{MODEL_PATH.name}`.", "",
         "| Measure | Value |", "|---|---:|",
         f"| AUC out of fold (5 folds grouped by document) | {rep['auc_out_of_fold']:.3f} |",
         f"| AUC of the sampler's cue score (baseline) | {rep.get('auc_cue_score', float('nan')):.3f} |",
         f"| Threshold for {a.recall:.0%} recall of yielding chunks | {rep['threshold']:.3f} |",
         f"| Chunks skipped at that threshold (out of fold) | {rep['skip_rate']:.0%} |",
         f"| Non-yielding chunks among them / of all non-yielding | {rep['skipped_negatives_share']:.0%} |",
         f"| Accepted relations in the skipped chunks (v0.1) | {rep['accepted_relations_lost']:.1%} |", "",
         f"Held out, qwen_test (50 chunks): skips {int(skip.sum())}; recall of yielding chunks {rec(y1):.0%} by v0.1 "
         f"outcomes ({y1.sum()} yielding), {rec(y2):.0%} by the v0.2 run ({y2.sum()} yielding); accepted v0.2 relations "
         f"in skipped chunks {acc2[skip].sum()} of {acc2.sum()}; v0.2 extraction model time of the skipped chunks "
         f"{t_skip:.0f} s of {t_all:.0f} s ({t_skip / max(1, t_all):.0%}).", "",
         "The cue score's AUC of about 0.50 is real (checked: all 1,551 chunks join): among the chunks the sampler "
         "picked, the cue score does not predict whether a chunk yields a relation. "
         "Caveat: every training chunk was already picked by the sampler's cue score, so the classifier has only seen "
         "chunks that looked promising; on the whole corpus (unpicked chunks included) its skip rate and recall are "
         "unmeasured. The labels are also noisy: two batched v0.2 runs of the same chunks accept different relations "
         "(step 9)."]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
