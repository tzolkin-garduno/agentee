"""Verifier v0.2 code paths (work plan §4.6): batching per chunk, one-verdict-per-label guard, fallback.
No database and no model."""
from __future__ import annotations

from agentee.config import load_settings
from agentee.verify import LabelVerdict, Verdicts, batches, make_spec


def rel(chunk, i):
    return {"quote_chunk": chunk, "relation_id": f"{chunk}:r{i}"}


def test_batches_group_by_chunk_and_split_evenly():
    flagged = [rel("d:0001", i) for i in range(1, 4)] + [rel("d:0002", i) for i in range(1, 14)]
    out = batches(flagged, 12)
    assert [len(b) for b in out] == [3, 7, 6]                     # 13 > 12: split 7 + 6, not 12 + 1
    assert all(len({r["quote_chunk"] for r in b}) == 1 for b in out)
    assert [r["relation_id"] for b in out for r in b] == [r["relation_id"] for r in flagged]
    assert batches([], 12) == []


def test_guard_and_fallback():
    spec = make_spec(load_settings("qwen_test"), conn=None)
    state = {"labels": ["v1", "v2", "v3"]}
    V = lambda lab, v="ACCEPT": LabelVerdict(label=lab, verdict=v, rationale="r")
    problem = spec.check_final(Verdicts(verdicts=[V("v1"), V("v1"), V("v4")]), state)
    assert "no verdict for v2, v3" in problem and "unknown labels v4" in problem and "given twice v1" in problem
    assert spec.check_final(Verdicts(verdicts=[V("v3"), V("v1"), V("v2", "REJECT")]), state) is None
    state = {"labels": ["v1", "v2"]}
    spec.check_final(Verdicts(verdicts=[V("v2")]), state)        # partial answer kept for the fallback
    fb = spec.fallback(state)
    assert [(v.label, v.verdict) for v in fb.verdicts] == [("v1", "REJECT"), ("v2", "ACCEPT")]
