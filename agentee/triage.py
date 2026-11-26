"""Triage (work plan §4.9, C7): skip chunks predicted to yield no accepted relation. A classifier, not an LLM agent.

Model: logistic regression on the chunk's embedding from the profile's embedding model (bge-m3 now), trained on labelled
chunk outcomes (v0.1's qwen_full chunks: "yields" = at least one accepted lead relation). The threshold is the highest
score that keeps `target_recall` of the yielding chunks out of fold (cross-validation grouped by document, so the chunks
of one document are never on both sides). Stored as JSON (weights, threshold, embedding model id, training report);
nothing is pickled.

Off by default (profile `triage.enabled`). When on, the pipeline scores every selected chunk not yet decided before
extraction, stores score and threshold in triage_decisions, and marks the skipped ones SKIPPED; they stay in the
database and a later run with triage off (or another threshold) extracts them.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

from agentee import db
from agentee.config import PIPELINE_DIR
from agentee.queries import q

MODEL_DIR = PIPELINE_DIR / "models"


def embed_texts(s, texts: list[str]) -> np.ndarray:
    from agentee.resolve import embed
    return np.vstack([embed(s, texts[i:i + 64]) for i in range(0, len(texts), 64)]) if texts else np.zeros((0, 1))


def _scores(model: dict, X: np.ndarray) -> np.ndarray:
    z = X @ np.asarray(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-z))


def threshold_for_recall(scores: np.ndarray, y: np.ndarray, target: float) -> float:
    """Highest threshold t such that the chunks scored >= t keep at least `target` of the positives."""
    pos = np.sort(scores[y == 1])
    k = int(np.floor((1 - target) * len(pos)))          # positives we may lose
    return float(pos[k]) if len(pos) else 0.0


def _auc(scores, y) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, scores))


def train(s, outcomes: Path, holdout: list[Path] = (), target_recall: float = 0.95, folds: int = 5,
          C: float = 1.0) -> tuple[dict, dict]:
    """(model, report). `outcomes`: chunk_outcomes JSONL(.gz) with text, doc_id, yields, n_accepted. Chunks listed
    in the `holdout` files are left out of training (and scored apart)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    def read(p: Path) -> list[dict]:
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            return [json.loads(x) for x in f]

    held = {r["chunk_id"] for p in holdout for r in read(p)}
    rows = [r for r in read(outcomes) if r["chunk_id"] not in held and r.get("chunk_status", "EXTRACTED") == "EXTRACTED"]
    X = embed_texts(s, [r["text"] for r in rows])
    y = np.array([int(r["yields"]) for r in rows])
    groups = np.array([r["doc_id"] for r in rows])
    acc = np.array([r.get("n_accepted", 0) for r in rows])
    oof = np.zeros(len(rows))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    thr = threshold_for_recall(oof, y, target_recall)
    skip = oof < thr
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X, y)
    model = {"kind": "logistic_regression_on_embedding", "embedding_model_id": s.embedding_model["model_id"],
             "dimension": int(X.shape[1]), "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
             "threshold": thr, "target_recall": target_recall, "trained": date.today().isoformat(),
             "training_file": str(outcomes.name), "training_sha256": hashlib.sha256(outcomes.read_bytes()).hexdigest(),
             "n_train": len(rows), "C": C}
    report = {"n": len(rows), "documents": len(set(groups)), "positives": int(y.sum()),
              "auc_out_of_fold": _auc(oof, y), "threshold": thr,
              "recall": float(1 - (skip & (y == 1)).sum() / max(1, y.sum())),
              "skip_rate": float(skip.mean()),
              "skipped_negatives_share": float((skip & (y == 0)).sum() / max(1, (y == 0).sum())),
              "accepted_relations_lost": float(acc[skip].sum() / max(1, acc.sum()))}
    if "score" in rows[0]:                              # baseline: the sampler's cue score
        report["auc_cue_score"] = _auc(np.array([r["score"] for r in rows]), y)
    model["report"] = report
    return model, report


def save(model: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=1), encoding="utf-8")
    return path


def load(s, path: str | Path) -> dict:
    p = s.resolve(str(path))
    model = json.loads(p.read_text(encoding="utf-8"))
    if model["embedding_model_id"] != s.embedding_model["model_id"]:
        raise SystemExit(f"triage model {p.name} was trained on {model['embedding_model_id']} embeddings; the profile "
                         f"uses {s.embedding_model['model_id']}")
    return model


def score(s, model: dict, texts: list[str]) -> np.ndarray:
    return _scores(model, embed_texts(s, texts))


def decide(s, doc_ids: list[str]) -> dict:
    """Score the selected chunks of these documents that have no triage decision yet; store the decisions; mark the
    skipped chunks SKIPPED. Returns counts."""
    cfg = s.profile_cfg.get("triage") or {}
    model = load(s, cfg["model"])
    thr = float(cfg.get("threshold", model["threshold"]))
    with db.connect(s) as c:
        rows = c.execute(q("triage.undecided_chunks"), {"doc_ids": doc_ids}).fetchall()
        if not rows:
            return {"scored": 0, "skipped": 0, "threshold": thr}
        sc = score(s, model, [r["text"] for r in rows])
        with c.transaction():
            with c.cursor() as cur:
                cur.executemany(q("triage.insert"), [{
                    "chunk_id": r["chunk_id"], "embedding_model_id": model["embedding_model_id"], "score": float(x),
                    "threshold": thr, "skipped": bool(x < thr)} for r, x in zip(rows, sc)])
            c.execute(q("triage.mark_skipped"), {"doc_ids": doc_ids})
    return {"scored": len(rows), "skipped": int((sc < thr).sum()), "threshold": thr}
