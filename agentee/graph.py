"""Stage 5 (v0.2), commit: PostgreSQL mirror first, then the graph engine (work plan §4.4, A1).

commit_pg(s, doc)   one PostgreSQL transaction writes the document's part of the graph mirror: graph_nodes,
                    graph_edges (replacing the document's previous edges), graph_domains, graph_memberships. This is the
                    system of record: every node and edge the engine holds is a row here, with the models that
                    extracted, verified and resolved it.  Document status -> COMMITTED_PG.
project(s, doc)     writes those rows to the engine (Neo4j now; `graph.engine: none` writes nothing) and marks them
                    projected.  Document status -> COMMITTED.  doc=None projects the whole run (rebuild).
rebuild(s)          empties the run's namespace in the engine and projects the whole mirror again.
sync(s)             projects the documents whose mirror rows the engine does not hold yet (after an engine failure).
check(s)            compares the engine with the mirror (nodes, labels, properties, edges, memberships).

Neo4j layout, unchanged for Koeema (docs/koeema_agentee_dependencies.md §3): nodes `:Primitive` plus
`:OrganizationalPrimitive|:TechnicalPrimitive` and the class label, key `uid = ns:entity_id`; edges CONTROLS,
COORDINATES_WITH, HAS_COMPLEMENTARITY_WITH, one per accepted lead relation, with relation_id (`ns:` + PostgreSQL id),
pg_relation_id, doc_id, date, year, chunk_ids, quote_hash, quote_hashes, plus (v0.2) extractor_model_id,
verifier_model_id, resolver_model_ids. Membership (ontology 0.9.3) is derived, never extracted: every committed
primitive with a structural edge has a MEMBERSHIP_DOMAIN edge to its document's `:EconomicDomain`, listing in
`doc_ids` the documents that retained it; a primitive left without structural edges loses it.
"""
from __future__ import annotations

from neo4j import GraphDatabase

from agentee import db
from agentee.queries import q

REL_TYPE = {"controls": "CONTROLS", "coordinatesWith": "COORDINATES_WITH",
            "hasComplementarityWith": "HAS_COMPLEMENTARITY_WITH"}
LAYER_LABEL = {"org": "OrganizationalPrimitive", "tech": "TechnicalPrimitive"}
BATCH = 1000


def driver(s):
    return GraphDatabase.driver(s.secret("EE_NEO4J_URI"), auth=(s.secret("EE_NEO4J_USER"), s.secret("EE_NEO4J_PASSWORD")))


def init(s) -> None:
    with driver(s) as d:
        d.execute_query(q("graph.constraint_primitive"))
        d.execute_query(q("graph.constraint_domain"))


# ------------------------------------------------------------------ PostgreSQL mirror
def commit_pg(s, doc_id: str) -> dict:
    ns = s.ns
    with db.connect(s) as conn:
        doc = conn.execute(q("commit.document"), {"doc_id": doc_id}).fetchone()
        rels = conn.execute(q("commit.relations"), {"doc_id": doc_id}).fetchall()
        ids = {r["subj_entity"] for r in rels} | {r["obj_entity"] for r in rels}
        ents = conn.execute(q("commit.entities"), {"entity_ids": list(ids)}).fetchall()
        dom = s.raw["domains"][doc["domain_id"]]
        dom_uid = f"{ns}:{doc['domain_id']}"
        uids = [f"{ns}:{e['entity_id']}" for e in ents]
        with conn.transaction():
            conn.execute(q("mirror.delete_document_edges"), {"doc_id": doc_id})
            with conn.cursor() as cur:
                cur.executemany(q("mirror.node_upsert"), [{
                    "uid": f"{ns}:{e['entity_id']}", "entity_id": e["entity_id"], "layer": e["layer"],
                    "labels": ["Primitive", LAYER_LABEL[e["layer"]], e["cls"]], "name": e["name"], "cls": e["cls"],
                    "naming": e["naming"], "is_issuer": e["is_issuer"], "lei": e["lei"], "isin": e["isin"],
                    "scope_doc_id": e["scope_doc_id"]} for e in ents])
                cur.executemany(q("mirror.edge_insert"), [{
                    "uid": f"{ns}:{r['relation_id']}", "pg_relation_id": r["relation_id"],
                    "type": REL_TYPE[r["predicate"]], "src_uid": f"{ns}:{r['subj_entity']}",
                    "dst_uid": f"{ns}:{r['obj_entity']}", "doc_id": doc_id, "date": doc["published_at"].date(),
                    "year": doc["year"], "chunk_ids": sorted({r["chunk_id"], r["quote_chunk"], *r["dup_chunks"]}),
                    "quote_hash": r["quote_hash"], "quote_hashes": sorted({r["quote_hash"], *r["dup_hashes"]}),
                    "extractor_model_id": r["extractor_model_id"], "verifier_model_id": r["verifier_model_id"],
                    "resolver_model_ids": r["resolver_model_ids"]} for r in rels])
            conn.execute(q("mirror.domain_upsert"), {"uid": dom_uid, "domain_id": doc["domain_id"], "name": dom["name"],
                                                     "description": " ".join(str(dom.get("description", "")).split())})
            conn.execute(q("mirror.memberships_add"), {"domain_uid": dom_uid, "doc_id": doc_id, "uids": uids})
            conn.execute(q("mirror.memberships_prune"))
    return {"nodes": len(ents), "edges": len(rels)}


# ------------------------------------------------------------------ projection to the engine
def _rows(conn, doc_id: str | None) -> dict:
    p = {"doc_id": doc_id}
    return {"nodes": conn.execute(q("mirror.nodes"), p).fetchall(),
            "edges": conn.execute(q("mirror.edges"), p).fetchall(),
            "domains": conn.execute(q("mirror.domains")).fetchall(),
            "memberships": conn.execute(q("mirror.memberships"), p).fetchall()}


def edge_props(ns: str, e: dict) -> dict:
    """Neo4j properties of a mirror edge (v0.1 names for Koeema, plus the provenance)."""
    return {"ns": ns, "relation_id": e["uid"], "pg_relation_id": e["pg_relation_id"], "doc_id": e["doc_id"],
            "date": e["date"], "year": e["year"], "chunk_ids": e["chunk_ids"], "quote_hash": e["quote_hash"],
            "quote_hashes": e["quote_hashes"], "extractor_model_id": e["extractor_model_id"],
            "verifier_model_id": e["verifier_model_id"], "resolver_model_ids": e["resolver_model_ids"]}


def _chunks(rows: list) -> list[list]:
    return [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)] or [[]]


def project(s, doc_id: str | None) -> dict:
    """Write the mirror rows of one document (doc_id) or of the whole run (None) to the engine."""
    with db.connect(s) as conn:
        rows = _rows(conn, doc_id)
        uids = [n["uid"] for n in rows["nodes"]]
        if s.graph_engine == "neo4j":
            ns = s.ns

            def tx(t):
                if doc_id is not None:
                    t.run(q("graph.delete_document_edges"), ns=ns, doc=doc_id)
                for part in _chunks([{k: n[k] for k in ("uid", "labels", "entity_id", "name", "cls", "naming",
                                                        "is_issuer", "lei", "isin", "scope_doc_id")}
                                     for n in rows["nodes"]]):
                    t.run(q("graph.merge_primitives"), rows=part, ns=ns)
                for part in _chunks([{"src": e["src_uid"], "dst": e["dst_uid"], "type": e["type"],
                                      "props": edge_props(ns, e)} for e in rows["edges"]]):
                    t.run(q("graph.create_edges"), rows=part)
                t.run(q("graph.merge_domains"), rows=[dict(x) for x in rows["domains"]], ns=ns)
                for part in _chunks([dict(m) for m in rows["memberships"]]):
                    t.run(q("graph.set_memberships"), rows=part, ns=ns)
                t.run(q("graph.prune_memberships"), ns=ns)

            with driver(s) as d, d.session() as sess:
                sess.execute_write(tx)
        with conn.transaction():
            conn.execute(q("mirror.mark_projected"), {"doc_id": doc_id})
            conn.execute(q("mirror.mark_nodes_projected"), {"uids": uids})
            conn.execute(q("mirror.mark_memberships_projected"), {"uids": uids})
    return {"engine": s.graph_engine, "nodes": len(rows["nodes"]), "edges": len(rows["edges"]),
            "memberships": len(rows["memberships"])}


def rebuild(s) -> dict:
    """The engine's copy of the run, rebuilt from the PostgreSQL mirror alone."""
    if s.graph_engine == "neo4j":
        delete_namespace(s, allow_protected=True)
        init(s)
    return project(s, None)


def sync(s) -> list[str]:
    """Project the documents the engine does not hold yet; returns their ids."""
    with db.connect(s) as conn:
        docs = [r["doc_id"] for r in conn.execute(q("mirror.unprojected_documents"))]
    for d in docs:
        project(s, d)
        with db.connect(s, autocommit=True) as conn:
            conn.execute(q("documents.set_status"), {"status": "COMMITTED", "doc_id": d})
    return docs


# ------------------------------------------------------------------ comparison engine <-> mirror
def snapshot(s) -> dict:
    """Canonical content of the run in Neo4j: nodes by uid, structural edges by relation_id, memberships."""
    with driver(s) as d:
        nodes = d.execute_query(q("graph.snapshot_nodes"), ns=s.ns).records
        edges = d.execute_query(q("graph.snapshot_edges"), ns=s.ns).records
    out = {"nodes": {r["uid"]: (tuple(sorted(r["labels"])), _canon(r["props"])) for r in nodes},
           "edges": {}, "memberships": {}}
    for r in edges:
        if r["type"] == "MEMBERSHIP_DOMAIN":
            out["memberships"][(r["src"], r["dst"])] = tuple(sorted(r["props"].get("doc_ids") or []))
        else:
            out["edges"][r["props"]["relation_id"]] = (r["type"], r["src"], r["dst"], _canon(r["props"]))
    return out


def _canon(props: dict) -> tuple:
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in props.items() if v is not None))


def mirror_snapshot(s) -> dict:
    """What snapshot() must return when the engine holds exactly the mirror."""
    ns = s.ns
    with db.connect(s) as conn:
        rows = _rows(conn, None)
    nodes = {n["uid"]: (tuple(sorted(n["labels"])), _canon({"uid": n["uid"], "ns": ns, **{k: n[k] for k in (
        "entity_id", "name", "cls", "naming", "is_issuer", "lei", "isin", "scope_doc_id")}})) for n in rows["nodes"]}
    nodes |= {x["uid"]: (("EconomicDomain",), _canon({"uid": x["uid"], "ns": ns, "domain_id": x["domain_id"],
                                                       "name": x["name"], "description": x["description"]}))
              for x in rows["domains"]}
    return {"nodes": nodes,
            "edges": {e["uid"]: (e["type"], e["src_uid"], e["dst_uid"], _canon(edge_props(ns, e))) for e in rows["edges"]},
            "memberships": {(m["node_uid"], m["domain_uid"]): tuple(sorted(m["doc_ids"])) for m in rows["memberships"]}}


def check(s) -> dict:
    """Differences between Neo4j and the mirror, per kind: only in the engine, only in the mirror, different."""
    eng, mir = snapshot(s), mirror_snapshot(s)
    out = {}
    for k in ("nodes", "edges", "memberships"):
        a, b = eng[k], mir[k]
        out[k] = {"engine": len(a), "mirror": len(b), "only_engine": sorted(set(a) - set(b))[:10],
                  "only_mirror": sorted(set(b) - set(a))[:10],
                  "different": sorted(x for x in set(a) & set(b) if a[x] != b[x])[:10]}
    out["equal"] = all(not (v["only_engine"] or v["only_mirror"] or v["different"]) for v in out.values()
                       if isinstance(v, dict))
    return out


# ------------------------------------------------------------------ counts and deletion
def counts(s) -> dict:
    with driver(s) as d:
        n = d.execute_query(q("graph.count_primitives"), ns=s.ns).records[0]["c"]
        e = d.execute_query(q("graph.count_edges_by_type"), ns=s.ns).records
    return {"nodes": n, **{r["t"]: r["c"] for r in e}}


def delete_namespace(s, allow_protected: bool = False) -> None:
    """Erase the run's nodes and edges in Neo4j. `allow_protected`: rebuild only (the mirror is kept)."""
    if s.protected and not allow_protected:
        raise SystemExit(f"profile {s.profile} is protected: its graph is never deleted")
    with driver(s) as d:
        d.execute_query(q("graph.delete_run_primitives"), ns=s.ns)
        d.execute_query(q("graph.delete_run_domains"), ns=s.ns)
