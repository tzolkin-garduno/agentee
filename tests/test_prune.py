"""W7 of the corpus-waves plan: pruning of tail primitives (A19, `agentee/prune.py`).

Graph used throughout (edges read both ways):
    S - R            core document (R, S anchors)
    R - B - X - Y    tail document: B 1 hop, X 2, Y 3
    P - Q            tail document, no anchor in the piece
    T1 - T2          tail document; T1 is mentioned in the core document, so an anchor
Largest piece S-R-B-X-Y: diameter 4, so half_diameter = 2 hops: Y too far, P and Q no anchor.
"""
from __future__ import annotations

from agentee import db, graph, prune
from agentee.queries import q

EDGES = [("S", "R", "DC"), ("R", "B", "DT"), ("B", "X", "DT"), ("X", "Y", "DT"), ("P", "Q", "DT"), ("T1", "T2", "DT")]
NODES = sorted({x for a, b, _ in EDGES for x in (a, b)})


def test_decide_half_diameter_and_fixed_hops():
    edges = [(a, b) for a, b, _ in EDGES]
    r = prune.decide(NODES, edges, {"R", "S", "T1"}, "half_diameter")
    assert (r["diameter"], r["largest_piece"], r["max_hops"]) == (4, 5, 2)
    assert r["distance"]["B"] == 1 and r["distance"]["X"] == 2 and r["distance"]["T2"] == 1
    assert r["pruned"] == {"Y": ("too_far", 3), "P": ("no_anchor", None), "Q": ("no_anchor", None)}
    assert r["edges_skipped"] == 2                                   # X-Y and P-Q
    r1 = prune.decide(NODES, edges, {"R", "S", "T1"}, 1)
    assert set(r1["pruned"]) == {"X", "Y", "P", "Q"} and r1["max_hops"] == 1
    assert prune.decide(NODES, list(reversed(edges)), {"T1", "S", "R"}, "half_diameter")["pruned"] == r["pruned"]


def test_diameter_odd_rounds_up_and_ignores_direction():
    r = prune.decide(list("abcd"), [("b", "a"), ("b", "c"), ("d", "c")], {"a"}, "half_diameter")
    assert (r["diameter"], r["max_hops"]) == (3, 2) and r["pruned"] == {"d": ("too_far", 3)}


def _seed(s):
    ns = s.ns
    with db.connect(s, autocommit=True) as c:
        for d, cls in (("DC", "core"), ("DT", "tail")):
            c.execute("INSERT INTO documents (doc_id, domain_id, published_at, year) VALUES (%s, 'car_manufacture', "
                      "'2024-01-01', 2024)", (d,))
            c.execute("INSERT INTO sample_documents (doc_id, decision, wave, issuer_class) VALUES (%s, 'candidate', "
                      "2, %s)", (d, cls))
            c.execute("INSERT INTO chunks (chunk_id, doc_id, seq, text) VALUES (%s, %s, 0, 'x')", (d + "_c", d))
        for n in NODES:
            c.execute("INSERT INTO entities (entity_id, layer, cls, name, naming) VALUES (%s, 'org', 'Firm', %s, "
                      "'named')", (n, "name " + n))
            c.execute("INSERT INTO graph_nodes (uid, entity_id, layer, labels, name, cls, naming, is_issuer) VALUES "
                      "(%s, %s, 'org', ARRAY['Primitive','OrganizationalPrimitive','Firm'], %s, 'Firm', 'named', false)",
                      (f"{ns}:{n}", n, "name " + n))
        c.execute("INSERT INTO mentions (mention_id, chunk_id, doc_id, text, layer, cls, naming, entity_id) VALUES "
                  "('m1', 'DC_c', 'DC', 'T1', 'org', 'Firm', 'named', 'T1')")
        for i, (a, b, d) in enumerate(EDGES):
            c.execute("INSERT INTO relations (relation_id, doc_id, chunk_id, predicate, subj_mention, obj_mention, "
                      "subj_entity, obj_entity, quote, quote_hash, quote_chunk, status) VALUES (%s, %s, %s, "
                      "'coordinatesWith', 'm', 'm', %s, %s, 'q', %s, %s, 'ACCEPTED')",
                      (f"r{i}", d, d + "_c", a, b, f"h{i}", d + "_c"))
            c.execute("INSERT INTO graph_edges (uid, pg_relation_id, type, src_uid, dst_uid, doc_id, date, year, "
                      "chunk_ids, quote_hash, quote_hashes) VALUES (%s, %s, 'COORDINATES_WITH', %s, %s, %s, "
                      "'2024-01-01', 2024, ARRAY[%s], %s, ARRAY[%s])",
                      (f"{ns}:r{i}", f"r{i}", f"{ns}:{a}", f"{ns}:{b}", d, d + "_c", f"h{i}", f"h{i}"))


def test_prune_run_writes_decisions_rebuilds_engine_and_is_idempotent(temp_run, tmp_path):
    s = temp_run
    _seed(s)
    graph.rebuild(s)
    dry = prune.run(s, dry_run=True, out_dir=tmp_path / "dry")
    assert (dry["anchors"], dry["kept"], dry["pruned"], dry["max_hops"]) == (3, 6, 3, 2)
    with db.connect(s) as c:
        assert c.execute("SELECT count(*) AS n FROM graph_pruned").fetchone()["n"] == 0   # dry run writes nothing
    assert graph.counts(s)["nodes"] == len(NODES)

    r = prune.run(s, out_dir=tmp_path / "real")
    assert r["pruned_by_reason"] == {"too_far": 1, "no_anchor": 2} and r["edges_skipped"] == 2
    assert (tmp_path / "real" / "prune_report.md").read_text().count("hops used **2**") == 1
    with db.connect(s) as c:
        rows = c.execute("SELECT uid, reason, distance FROM graph_pruned ORDER BY uid").fetchall()
        assert [(x["uid"].split(":")[1], x["reason"], x["distance"]) for x in rows] == [
            ("P", "no_anchor", None), ("Q", "no_anchor", None), ("Y", "too_far", 3)]
        assert c.execute("SELECT count(*) AS n FROM graph_nodes").fetchone()["n"] == len(NODES)  # nothing deleted
        assert c.execute(q("prune.latest")).fetchone()["kept"] == 6
    counts = graph.counts(s)
    assert counts["nodes"] == 6 and counts["COORDINATES_WITH"] == 4
    assert graph.check(s)["equal"]                                   # engine = mirror minus pruned

    prune.run(s, out_dir=tmp_path / "again")                         # second call: same decisions
    with db.connect(s) as c:
        again = c.execute("SELECT uid, reason, distance FROM graph_pruned ORDER BY uid").fetchall()
        assert [(x["uid"], x["reason"], x["distance"]) for x in again] == [
            (x["uid"], x["reason"], x["distance"]) for x in rows]
        assert c.execute("SELECT count(*) AS n FROM prune_runs").fetchone()["n"] == 2
    graph.project(s, "DT")                                           # a per-document projection keeps them out too
    assert graph.counts(s)["nodes"] == 6 and graph.check(s)["equal"]
