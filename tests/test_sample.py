"""Sampling (sampling_criteria.md, D12): the allocation reproduces qwen_full's 4,000-chunk sample from its scores.

A fresh rescore of every candidate chunk with bge-m3 gave bit-identical scores and document decisions on 2026-11-20
(tests/check_sample_redraw.py); with identical scores, the allocation alone decides the picks. No database, no model.
"""
from __future__ import annotations

import json
from pathlib import Path

from agentee import sample
from agentee.config import load_settings

REF = Path(__file__).resolve().parents[1] / "results/qwen_full_v0_1_sample.json"


def test_allocation_reproduces_the_qwen_full_sample():
    s = load_settings("qwen_full")
    ref = json.loads(REF.read_text())
    chunks = [{"chunk_id": r["chunk_id"], "issuer": r["issuer"], "year": r["year"], "score": float(r["score"])}
              for r in ref["chunks"]]
    budget = s.raw["sampling"]["budget_chunks"]
    assert budget == 4000                                     # qwen_full is the 4,000-chunk sample (A13)
    cells, per_cell = sample.allocate(chunks, budget, s.raw["sampling"]["min_per_cell"])
    assert (len(cells), per_cell) == (160, 8)
    old = {r["chunk_id"]: r["picked_by"] for r in ref["chunks"]}
    assert all(old[c["chunk_id"]] == c.get("picked_by") for c in chunks)


def test_budget_all_picks_every_candidate():
    chunks = [{"chunk_id": str(i), "issuer": "A" if i % 2 else "B", "year": 2020 + i % 3, "score": i / 10}
              for i in range(10)]
    sample.allocate(chunks, "all", 8)
    assert all(c.get("picked_by") for c in chunks)
