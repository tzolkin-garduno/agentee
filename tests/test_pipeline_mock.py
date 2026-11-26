"""Stage workers (work plan §4.8, C6, C12) with the scripted model: full run, attribution and timing per document and
stage, interruption and resume. Run: AGENTEE_E2E=1 ../.venv/bin/python -m pytest tests/test_pipeline_mock.py
"""
from __future__ import annotations

import os
import threading

import pytest
from psycopg.types.json import Jsonb

from agentee import db, graph, pipeline, reset
from agentee.ingest import ingest_document, load_metadata, seed_issuers
from agentee.llm import LLMError, MockLLM
from agentee.queries import q, statements

from test_e2e_mock import DOCS, responder

pytestmark = pytest.mark.skipif(not os.environ.get("AGENTEE_E2E"), reason="set AGENTEE_E2E=1")


def ingest(s) -> None:
    graph.init(s)
    metas = {m.doc_id: m for m in load_metadata(s)}
    with db.connect(s) as c:
        seed_issuers(c, list(metas.values()))
        c.commit()
        for d in DOCS:
            ingest_document(c, s, metas[d])
            c.commit()


def llms(s, fail_after: int | None = None) -> dict:
    """Mock clients standing in for the profile's model; with fail_after, the extractor's server goes down after
    that many calls (LLMError, as when the model server dies)."""
    calls = {"n": 0}
    lock = threading.Lock()

    def flaky(agent, system, messages, schema):
        if agent == "extractor" and fail_after is not None:
            with lock:
                calls["n"] += 1
                if calls["n"] > fail_after:
                    raise LLMError("model server down (test)")
        return responder(agent, system, messages, schema)

    mid = s.agent_cfg("extractor")["model"]
    ext = MockLLM(flaky, model_id=mid, concurrency=4)
    other = MockLLM(responder, model_id=mid, concurrency=4)
    return {"extractor": ext, "resolver": other, "verifier": other}


def rows(s) -> list[tuple[str, str]]:
    with db.connect(s) as c:
        return [(r["doc_id"], r["status"]) for r in c.execute(q("documents.list_by_date"))]


def counts(s) -> dict:
    with db.connect(s) as c:
        n = lambda sql: c.execute(sql).fetchone()["n"]
        return {"mentions": n("SELECT count(*) n FROM mentions"), "relations": n("SELECT count(*) n FROM relations"),
                "accepted": n("SELECT count(*) n FROM relations WHERE status = 'ACCEPTED' AND duplicate_of IS NULL"),
                "edges": n("SELECT count(*) n FROM graph_edges")}


def test_stage_workers_attribution_interruption_and_resume(temp_run):
    s = temp_run
    ingest(s)
    with db.connect(s, autocommit=True) as c:
        rid = c.execute(q("runlog.insert"), {"command": "test", "config": Jsonb({})}).fetchone()["run_log_id"]

    # 1. interrupted: the extractor's server dies after 20 calls; the run stops with the error, nothing is lost
    with pytest.raises(LLMError):
        pipeline.run(s, llms(s, fail_after=20), rows(s), "COMMITTED", rid, echo=lambda m: None)
    with db.connect(s, autocommit=True) as c:
        n = lambda sql: c.execute(sql).fetchone()["n"]
        done_chunks = n("SELECT count(*) n FROM chunks WHERE status = 'EXTRACTED'")
        assert 0 < done_chunks < n("SELECT count(*) n FROM chunks WHERE selected")
        assert n("SELECT count(*) n FROM work_items WHERE stage = 'EXTRACT' AND status = 'FAILED'") > 0
        # a hard kill leaves items RUNNING: simulate one, the next run must take it back
        c.execute("UPDATE work_items SET status = 'RUNNING' WHERE work_item_id = "
                  "(SELECT min(work_item_id) FROM work_items WHERE stage = 'EXTRACT' AND status = 'READY')")

    # 2. resumed: finishes every document
    pipeline.run(s, llms(s), rows(s), "COMMITTED", rid, echo=lambda m: None)
    assert {st for _, st in rows(s)} == {"COMMITTED"}
    assert graph.check(s)["equal"]
    resumed = counts(s)
    with db.connect(s, autocommit=True) as c:
        n = lambda sql: c.execute(sql).fetchone()["n"]
        assert n("SELECT count(*) n FROM chunks WHERE selected AND status <> 'EXTRACTED'") == 0
        assert n("SELECT count(*) n FROM work_items WHERE status IN ('READY', 'RUNNING')") == 0
        assert n("SELECT count(*) n FROM agent_runs WHERE status = 'RUNNING'") == 0
        # attribution (C12): every call and run belongs to a document, a stage and a work item
        assert n("SELECT count(*) n FROM model_calls WHERE doc_id IS NULL OR stage IS NULL OR work_item_id IS NULL") == 0
        assert n("SELECT count(*) n FROM agent_runs WHERE work_item_id IS NULL") == 0
        assert n("SELECT count(*) n FROM agent_runs WHERE prompt_sha256 IS NULL") == 0
        reg = c.execute(q("registry.run_get", registry=s.registry_schema), {"run_id": s.profile}).fetchone()
        hashes = c.execute(f'SELECT prompt_sha256 FROM "{s.registry_schema}".runs WHERE run_id = %(r)s',
                           {"r": s.profile}).fetchone()["prompt_sha256"]
        assert reg and set(hashes) == {"extractor", "extractor_patch", "resolver", "verifier"}
        assert n(f"SELECT count(*) n FROM agent_runs WHERE agent = 'verifier' AND prompt_sha256 <> '{hashes['verifier']}'") == 0
        assert n("""SELECT count(*) n FROM model_calls m JOIN work_items w USING (work_item_id)
                    WHERE w.doc_id <> m.doc_id OR w.stage <> m.stage""") == 0
        # one timing row per document and stage of the resumed run, with the model calls of that document
        rt = c.execute("""SELECT stage, count(DISTINCT doc_id) d, sum(n_calls) calls FROM running_times
                          WHERE run_log_id = %(r)s AND status = 'ok' GROUP BY stage""", {"r": rid}).fetchall()
        by = {r["stage"]: r for r in rt}
        assert by["EXTRACTED"]["d"] > 0 and by["RESOLVED"]["d"] == len(DOCS) and by["COMMITTED"]["d"] == len(DOCS)
        assert by["VERIFIED"]["calls"] == n("SELECT count(*) n FROM model_calls WHERE stage = 'VERIFY'")

    # 3. the same documents run in one go give the same result (the mock is deterministic)
    with db.connect(s) as c:
        with c.transaction():
            for lv in ("relations", "resolution", "entities"):
                for st in statements(f"reset.delete.{lv}"):
                    c.execute(st)
    graph.delete_namespace(s)
    pipeline.run(s, llms(s), rows(s), "COMMITTED", rid, echo=lambda m: None)
    assert counts(s) == resumed and graph.check(s)["equal"]


def test_until_stops_after_the_requested_stage(temp_run):
    s = temp_run
    ingest(s)
    pipeline.run(s, llms(s), rows(s), "RESOLVED", 0, echo=lambda m: None)
    assert {st for _, st in rows(s)} == {"RESOLVED"}
    with db.connect(s) as c:
        assert c.execute("SELECT count(*) n FROM verification_decisions").fetchone()["n"] == 0
