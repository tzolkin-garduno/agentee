"""End-to-end run with a scripted model, self-contained: a throwaway profile (own schema, own registry schema, own
Neo4j namespace) is initialised, ingests the 12 documents of the qwen_test sample, runs extraction, resolution,
verification and commit through the query catalogue, is reset, and is removed at the end.

Exercises every stage and guard: extractor tool call, code repairs (wrong sentence id, self-relation) and the patch
step, resolver SAME guard, batched verifier with its one-verdict-per-label guard, Neo4j commit. Run: AGENTEE_E2E=1 ../.venv/bin/python -m pytest tests/test_e2e_mock.py  (needs PostgreSQL, Neo4j, the corpus).
"""
from __future__ import annotations

import json
import os
import re

import pytest

from agentee import db, extract, graph, resolve, verify
from agentee.ingest import chunk_sentences, ingest_document, load_metadata, seed_issuers
from agentee.llm import MockLLM
from agentee.queries import q

pytestmark = pytest.mark.skipif(not os.environ.get("AGENTEE_E2E"), reason="set AGENTEE_E2E=1")

GENERIC = ["puce", "logiciels", "véhicules", "recharge", "plateforme", "batteries"]
TECH_PAIRS = ["moteurs", "systèmes", "modules", "composants", "équipements", "matériaux", "fours", "chariots"]
NAMED_ORGS = ["Tesla", "Volkswagen-CARIAD", "CARIAD", "Volkswagen Group", "STMicroelectronics", "Ekinops", "ecotel",
              "Edenred", "Dassault Systèmes",
              "Schneider Electric Carina"]   # in one of DOCS; trigram candidate of SCHNEIDER ELECTRIC SE, not an exact alias


def sentence_with(text: str, word: str) -> str | None:
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        if word.casefold() in sent.casefold() and len(sent) > 20:
            return sent.strip()
    return None


def responder(agent, system, messages, schema):
    task = messages[0]["content"]
    turn = (len(messages) + 1) // 2
    if agent == "extractor":
        if task.startswith("Your answer for passage"):       # patch step: drop every faulty item
            return {"thought": "Drop them.", "action": {"tool": "final_answer", "answer": {"mentions": [], "relations": []}}}
        cid = task.split("PASSAGE ")[1].split(" ")[0]
        if turn == 1 and cid.endswith(":0001"):
            return {"thought": "Check the previous chunk.", "action": {"tool": "read_neighbor", "args": {"direction": "previous"}}}
        passage = task.split("<<<")[1].split(">>>")[0]
        sents = {int(k): v for k, v in re.findall(r"^\[s(\d+)\] (.*)$", passage, re.M)}
        sid_of = lambda w: next((k for k, v in sents.items() if w.casefold() in v.casefold()), None)
        issuer = task.split("Issuer: ")[1].split(" (")[0]
        mentions, relations = [], []
        if sid_of(issuer):
            mentions.append({"id": "m1", "text": issuer, "sid": sid_of(issuer), "cls": "Firm", "naming": "named",
                             "issuer_ref": True})
            relations.append({"predicate": "controls", "subject": "m1", "object": "m1", "sids": [sid_of(issuer)]})
        for w in GENERIC:
            if sid_of(w) and mentions:
                # cited with the issuer's sentence id: the code finds it in its own sentence (sid_fixed)
                mentions.append({"id": "m2", "text": w, "sid": mentions[0]["sid"], "cls": "Product",
                                 "naming": "generic", "issuer_ref": False})
                relations.append({"predicate": "controls", "subject": "m1", "object": "m2",
                                  "sids": sorted({mentions[0]["sid"], sid_of(w)})})
                break
        tech = [w for w in TECH_PAIRS if sid_of(w)][:3]       # complementarity is always flagged for the verifier
        for j, w in enumerate(tech):
            mentions.append({"id": f"m{30 + j}", "text": w, "sid": sid_of(w), "cls": "Component", "naming": "generic",
                             "issuer_ref": False})
        for j in range(1, len(tech)):
            relations.append({"predicate": "hasComplementarityWith", "subject": "m30", "object": f"m{30 + j}",
                              "sids": sorted({sid_of(tech[0]), sid_of(tech[j])})[:3]})
        for k, name in enumerate(NAMED_ORGS):
            if sid_of(name) and name.casefold() != issuer.casefold():
                mentions.append({"id": f"m{10 + k}", "text": name, "sid": sid_of(name), "cls": "Firm",
                                 "naming": "named", "issuer_ref": False})
                if mentions[0]["id"] == "m1":                # coordination is always flagged for the verifier
                    relations.append({"predicate": "coordinatesWith", "subject": "m1", "object": f"m{10 + k}",
                                      "sids": sorted({mentions[0]["sid"], sid_of(name)})})
        if cid.endswith(":0002"):                            # mostly invented mentions: a patch is asked for
            mentions = mentions[:1] + [{"id": f"m{90 + i}", "text": f"Zzyzx Holding {i}", "sid": 1, "cls": "Firm",
                                        "naming": "named", "issuer_ref": False} for i in range(3)]
            relations = []
        return {"thought": "Done.", "action": {"tool": "final_answer", "answer": {"mentions": mentions, "relations": relations}}}
    if agent == "resolver":
        cand = re.findall(r"^- (\S+): ", task.split("CANDIDATES")[1], re.M)[0]
        assert "PROFILE" in task                       # the closest candidates come with their profile (C4)
        if turn == 1:  # SAME on an entity neither shown nor opened: must be refused
            return {"thought": "Same.", "action": {"tool": "final_answer", "answer": {
                "decision": "SAME", "entity_id": "iss:NOT_SHOWN", "low_confidence": False, "rationale": "same name"}}}
        return {"thought": "Same.", "action": {"tool": "final_answer", "answer": {
            "decision": "SAME", "entity_id": cand, "low_confidence": False, "rationale": "same entity"}}}
    if agent == "verifier":
        labels = re.findall(r"^(v\d+): ", task, re.M)
        if turn == 1 and len(labels) > 1:                   # first answer misses a label: must be sent back
            labels = labels[:-1]
        return {"thought": "Stated.", "action": {"tool": "final_answer", "answer": {"verdicts": [
            {"label": x, "verdict": "ACCEPT", "rationale": "ok"} for x in labels]}}}
    raise AssertionError(agent)


DOCS = ["FCECO009000_20081021", "FCECO009027_20081022", "FCCNS014633_20081023", "FCECO009087_20081027",
        "FCCNS014712_20081029", "FCECO009263_20081106", "FCECO010426_20090213", "FCCNS017325_20090219",
        "FCCNS019934_20090529", "FCCNS023015_20091015", "FCCNS028820_20100713", "FCECO017664_20100913"]


def test_end_to_end(temp_run):
    s = temp_run                                         # registered and initialised (tests/conftest.py)
    llm = MockLLM(responder, model_id=s.agent_cfg("extractor")["model"])   # stands in for the profile's model
    graph.init(s)
    metas = {m.doc_id: m for m in load_metadata(s)}
    with db.connect(s) as c:
        assert seed_issuers(c, list(metas.values())) > 0
        c.commit()
        for d in DOCS:                                     # ingest
            ingest_document(c, s, metas[d])
            c.commit()
    llm.concurrency = 4                                   # extraction across documents, 4 chunks in flight
    ext = extract.run_documents(s, llm, DOCS)
    assert all(e["failed"] == 0 for e in ext.values()) and sum(e["chunks"] for e in ext.values()) > len(DOCS)
    llm.concurrency = 1
    for d in DOCS:                                        # resolution in date order
        resolve.run_document(s, llm, d)
        verify.run_document(s, llm, d)
        graph.commit_pg(s, d)                            # mirror first (system of record)
        graph.project(s, d)                              # then the engine, from the mirror
    with db.connect(s, autocommit=True) as c:
        n = lambda sql: c.execute(sql).fetchone()["n"]
        assert n("SELECT count(*) n FROM chunks") > 0
        # numbered sentences: every chunk has them and they are exact slices of the chunk text
        assert n("SELECT count(*) n FROM chunks k WHERE NOT EXISTS (SELECT 1 FROM sentences x WHERE x.chunk_id = k.chunk_id)") == 0
        assert n("SELECT count(*) n FROM sentences x JOIN chunks k USING (chunk_id) "
                 "WHERE substr(k.text, x.char_start + 1, x.char_end - x.char_start) <> x.text") == 0
        first = c.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT 1").fetchone()["chunk_id"]
        assert [r["sid"] for r in chunk_sentences(c, first)][:3] == [1, 2, 3]
        # provenance (work plan A2): every run, call, mention and judged relation points to a registered model
        assert n("SELECT count(*) n FROM agent_runs WHERE model_id IS NULL") == 0
        assert n("SELECT count(*) n FROM model_calls WHERE model_id IS NULL OR served_model IS NULL") == 0
        assert n("SELECT count(*) n FROM model_calls WHERE params IS NULL") == 0
        assert n("SELECT count(*) n FROM model_calls WHERE agent = 'extractor' AND (params->>'concurrency')::int = 4") > 0
        assert n("SELECT count(*) n FROM mentions WHERE extractor_run_id IS NULL") == 0
        assert n("SELECT count(*) n FROM relations WHERE extractor_run_id IS NULL") == 0
        assert n("SELECT count(*) n FROM relations r JOIN verification_decisions v USING (relation_id) "
                 "WHERE r.verifier_run_id IS DISTINCT FROM v.agent_run_id") == 0
        assert n("SELECT count(*) n FROM entities WHERE embedding IS NOT NULL AND embedding_model_id <> 'bge_m3'") == 0
        assert n("SELECT count(*) n FROM entities WHERE naming = 'named' AND NOT is_issuer AND embedding IS NULL") == 0
        assert n("SELECT count(*) n FROM mentions") > 0
        assert n("SELECT count(*) n FROM mentions WHERE resolution IS NULL") == 0
        assert n("SELECT count(*) n FROM relations WHERE subj_mention = obj_mention") == 0   # invalid item dropped
        # extractor v0.2: repairs logged, patch asked once where most items were invalid, then dropped
        assert n("SELECT count(*) n FROM extraction_repairs WHERE kind = 'sid_fixed'") > 0
        assert n("SELECT count(*) n FROM extraction_repairs WHERE kind = 'dropped_self'") > 0
        assert n("SELECT count(*) n FROM extraction_repairs WHERE kind = 'sent_to_patch'") > 0
        assert n("SELECT count(*) n FROM agent_runs WHERE agent = 'extractor' AND task_key LIKE '%#patch'") > 0
        assert n("SELECT count(*) n FROM mentions WHERE text LIKE 'Zzyzx%'") == 0
        # mentions located in the chunk text, relations citing sentences, quotes rebuilt from them
        assert n("SELECT count(*) n FROM mentions m JOIN chunks k USING (chunk_id) WHERE m.sid IS NULL "
                 "OR substr(k.text, m.char_start + 1, m.char_end - m.char_start) <> m.text") == 0
        assert n("SELECT count(*) n FROM relations WHERE sids IS NULL OR quote_chunk <> chunk_id") == 0
        # verifier v0.2: one task per chunk with flagged relations (batches of at most max_batch), guard exercised
        assert n("SELECT count(*) n FROM agent_runs WHERE agent = 'verifier'") == n(
            "SELECT count(DISTINCT verifier_run_id) n FROM relations WHERE verifier_run_id IS NOT NULL")
        assert n("SELECT count(*) n FROM agent_runs WHERE agent = 'verifier'") < n(
            "SELECT count(*) n FROM verification_decisions")
        assert n("SELECT count(*) n FROM agent_steps s JOIN agent_runs r USING (agent_run_id) "
                 "WHERE r.agent = 'verifier' AND s.kind = 'REJECTED'") > 0
        assert n("SELECT count(*) n FROM relations WHERE status = 'FLAGGED'") == 0
        assert n("SELECT count(*) n FROM relations WHERE status='ACCEPTED'") > 0
        assert n("SELECT count(*) n FROM resolution_decisions WHERE rule='agent' AND decision='SAME'") > 0
        assert n("SELECT count(*) n FROM agent_steps s JOIN agent_runs r USING (agent_run_id) "
                 "WHERE r.agent='resolver' AND s.kind='REJECTED'") > 0
        # issuer self-references resolve to the issuer entity
        assert n("SELECT count(*) n FROM mentions m WHERE issuer_ref AND entity_id NOT LIKE 'iss:%'") == 0
        accepted = n("SELECT count(*) n FROM relations WHERE status='ACCEPTED' AND duplicate_of IS NULL")
    # the engine holds exactly the mirror, after per-document commits and after a full rebuild (work plan A1)
    chk = graph.check(s)
    assert chk["equal"], chk
    before = graph.snapshot(s)
    graph.rebuild(s)
    assert graph.check(s)["equal"] and graph.snapshot(s) == before
    with db.connect(s, autocommit=True) as c:
        n = lambda sql: c.execute(sql).fetchone()["n"]
        assert n("SELECT count(*) n FROM graph_edges") == accepted
        assert n("SELECT count(*) n FROM graph_edges WHERE projected_at IS NULL") == 0
        assert n("SELECT count(*) n FROM graph_edges WHERE extractor_model_id IS NULL") == 0
        assert n("SELECT count(*) n FROM graph_edges e JOIN relations r ON r.relation_id = e.pg_relation_id "
                 "WHERE r.verifier_run_id IS NOT NULL AND e.verifier_model_id IS NULL") == 0
        assert n("SELECT count(*) n FROM graph_edges WHERE resolver_model_ids IS NULL") == 0
    edge = next(iter(before["edges"].values()))
    assert dict(edge[3])["extractor_model_id"] == s.agent_cfg("extractor")["model"]
    counts = graph.counts(s)
    print(json.dumps(counts))
    assert counts["nodes"] > 0
    assert sum(v for k, v in counts.items() if k in ("CONTROLS", "COORDINATES_WITH", "HAS_COMPLEMENTARITY_WITH")) == accepted
    # reset from relations, then from all, through the reset command; then drop the schema
    import sys
    from agentee import reset
    for args in (["--from", "relations"], ["--from", "all"], ["--drop-schema"]):
        sys.argv = ["reset", "--profile", s.profile, "--config", str(s.path), *args, "--yes"]
        reset.main()
        if args[-1] == "relations":
            with db.connect(s) as c:
                assert c.execute(q("reset.count.relations")).fetchone()["verification_decisions"] == 0
                assert n_rows(c, "SELECT count(*) n FROM documents WHERE status IN ('VERIFIED', 'COMMITTED_PG', "
                                 "'COMMITTED')") == 0
                assert n_rows(c, "SELECT count(*) n FROM relations WHERE status <> 'DRAFT'") == 0
                assert n_rows(c, "SELECT count(*) n FROM mentions WHERE resolution IS NULL") == 0   # resolution kept
        if args[-1] == "all":
            with db.connect(s) as c:
                assert n_rows(c, "SELECT count(*) n FROM documents") == 0
                assert c.execute(q("registry.run_get", registry=s.registry_schema),
                                 {"run_id": s.profile}).fetchone() is None
    with db.connect(s) as c:
        assert n_rows(c, f"SELECT count(*) n FROM pg_namespace WHERE nspname = '{s.schema}'") == 0
    assert graph.counts(s)["nodes"] == 0


def n_rows(c, sql_text: str) -> int:
    return c.execute(sql_text).fetchone()["n"]
