"""Stage 4, relation checks (code) and the verifier agent (flagged relations only), v0.2.

Code checks: both endpoints resolved to primitives, layer signature after resolution, no self-relation,
quote still verbatim in its chunk, duplicates (same document, predicate and entity pair) merged under a lead.
Flagged for the verifier (unchanged, work plan A9): every hasComplementarityWith, every coordinatesWith, and every
controls whose quote does not contain both mention surfaces.

Verifier agent (work plan §4.6, C3): one task per chunk with flagged relations, the passage shown once as numbered
sentences, the relations listed under short labels (v1, v2, ...) with the sentences they cite. Decides ACCEPT /
REJECT for each, against the ontology definition. A chunk with more than `max_batch` flagged relations is split.
Guard: exactly one verdict per label; a missing or unknown label is sent back once; at the step limit, the labels
still without a verdict are REJECTED (fallback). Tools: read_neighbor (chunk before/after), get_entity_profile
(endpoints of the batch only).
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

from agentee import db
from agentee.agent import AgentSpec, Harness, Tool, ToolError, Trace
from agentee.queries import q
from agentee.work import in_context
from agentee.ontology import SIGNATURE, SYMMETRIC, ontology_text
from agentee.resolve import profile
from agentee.text import mention_in, quote_in


def run_checks(conn, doc_id: str) -> dict:
    rows = conn.execute(q("checks.draft_relations"), {"doc_id": doc_id}).fetchall()
    stats = collections.Counter()
    leads: dict[tuple, str] = {r["key"]: r["relation_id"]
                               for r in conn.execute(q("checks.leads"), {"doc_id": doc_id})}

    def set_status(rid, status, reason=None, flag=None, dup=None):
        conn.execute(q("relations.set_check"), {"status": status, "reject_reason": reason, "flag_reason": flag,
                                                "duplicate_of": dup, "relation_id": rid})
        stats[status if status != "REJECTED" else f"REJECTED:{reason}"] += 1

    for r in rows:
        rid = r["relation_id"]
        if "NOT_A_PRIMITIVE" in (r["subj_res"], r["obj_res"]):
            set_status(rid, "REJECTED", "endpoint_not_primitive"); continue
        if not r["subj_entity"] or not r["obj_entity"]:
            set_status(rid, "REJECTED", "endpoint_unresolved"); continue
        if (r["subj_layer"], r["obj_layer"]) != SIGNATURE[r["predicate"]]:
            set_status(rid, "REJECTED", "layer_signature"); continue
        if r["subj_entity"] == r["obj_entity"]:
            set_status(rid, "REJECTED", "self_relation"); continue
        if not quote_in(r["quote"], r["quote_text"]):
            set_status(rid, "REJECTED", "quote_not_found"); continue
        a, b = r["subj_entity"], r["obj_entity"]
        if r["predicate"] in SYMMETRIC and b < a:
            a, b = b, a
        key = f"{r['predicate']}|{a}|{b}"
        if key in leads:
            set_status(rid, "DUPLICATE", dup=leads[key]); continue
        leads[key] = rid
        if r["predicate"] == "hasComplementarityWith":
            set_status(rid, "FLAGGED", flag="complementarity")
        elif r["predicate"] == "coordinatesWith":
            set_status(rid, "FLAGGED", flag="coordination")
        elif not (mention_in(r["subj_text"], r["quote"]) and mention_in(r["obj_text"], r["quote"])):
            set_status(rid, "FLAGGED", flag="controls_surface")
        else:
            set_status(rid, "ACCEPTED")
    return dict(stats)


# ------------------------------------------------------------------ verifier agent
class NeighborArgs(BaseModel):
    direction: Literal["previous", "next"]


class ProfileArgs(BaseModel):
    entity_id: str = Field(description="the subject or object entity id")


class LabelVerdict(BaseModel):
    label: str = Field(description="the relation label: v1, v2, ...")
    verdict: Literal["ACCEPT", "REJECT"]
    rationale: str = Field(description="one short sentence", json_schema_extra={"maxLength": 200})


class Verdicts(BaseModel):
    verdicts: list[LabelVerdict]


SYSTEM = """You are the verifier agent of an economic-ecosystem knowledge-graph pipeline. You receive one passage, as
numbered sentences, and the relations the extractor proposed from it, each with the sentences it cites. For each
relation, ACCEPT it only if the cited sentences (read in the passage) state or describe this relation between these
two entities, as the ontology defines it. REJECT co-mentions, generic association, similarity, competition, goals or
plans that are not productive relations, and relations whose endpoints the sentences do not link. Do not repair a
relation: judge it as it is. Judge each relation on its own; give exactly one verdict per label.

{ontology}"""


def make_spec(s, conn) -> AgentSpec:
    cfg = s.agent_cfg("verifier")

    def read_neighbor(args: NeighborArgs, state: dict):
        nb = state["neighbors"].get(args.direction)
        if nb is None:
            raise ToolError(f"there is no {args.direction} chunk")
        return f"{nb['chunk_id']}:\n{nb['text']}"

    def get_profile(args: ProfileArgs, state: dict):
        if args.entity_id not in state["entities"]:
            raise ToolError("only the subjects and objects of these relations can be opened")
        return profile(conn, args.entity_id)

    def check(ans: Verdicts, state: dict) -> str | None:
        given = [v.label for v in ans.verdicts]
        state["last"] = {v.label: v for v in ans.verdicts if v.label in state["labels"]}
        missing = [x for x in state["labels"] if x not in given]
        unknown = sorted(set(given) - set(state["labels"]))
        twice = sorted({x for x in given if given.count(x) > 1})
        if not (missing or unknown or twice):
            return None
        return "; ".join(p for p in (f"no verdict for {', '.join(missing)}" if missing else "",
                                     f"unknown labels {', '.join(unknown)}" if unknown else "",
                                     f"labels given twice {', '.join(twice)}" if twice else "") if p) + \
            ". Answer again with exactly one verdict per label."

    def fallback(state: dict):
        last = state.get("last", {})
        return Verdicts(verdicts=[last.get(x) or LabelVerdict(label=x, verdict="REJECT",
                                                              rationale="step limit reached without a verdict")
                                  for x in state["labels"]])

    return AgentSpec(
        name="verifier", system=SYSTEM.format(ontology=ontology_text(str(s.ontology_path))),
        tools=(Tool("read_neighbor", "Read the chunk before or after the passage.", NeighborArgs, read_neighbor),
               Tool("get_entity_profile", "Profile of a subject or object entity of these relations.", ProfileArgs,
                    get_profile)),
        final_schema=Verdicts, effort=cfg["effort"], max_steps=cfg["max_steps"], check_final=check,
        fallback=fallback, final_hint="one verdict per relation label")


def task_text(doc: dict, chunk: dict, sentences: list[dict], batch: list[dict]) -> str:
    lines = "\n".join(f"[s{x['sid']}] {x['text']}" for x in sentences)
    rels = []
    for i, r in enumerate(batch, 1):
        cites = ", ".join(f"s{k}" for k in r["sids"]) if r.get("sids") else f'quote "{r["quote"]}"'
        rels.append(f"v{i}: {r['subj_name']} [{r['subj_cls']}, {r['subj_entity']}; written \"{r['subj_text']}\"] "
                    f"—{r['predicate']}→ {r['obj_name']} [{r['obj_cls']}, {r['obj_entity']}; written "
                    f"\"{r['obj_text']}\"] · cites {cites} · flag: {r['flag_reason']}")
    return f"""DOCUMENT {doc['doc_id']} — issuer {doc['keyword_search']}, published {doc['published_at']:%Y-%m-%d}

PASSAGE {chunk['chunk_id']}
<<<
{lines}
>>>

RELATIONS TO JUDGE
{chr(10).join(rels)}

Give one verdict, ACCEPT or REJECT, for each label."""


def batches(flagged: list[dict], max_batch: int) -> list[list[dict]]:
    """Flagged relations grouped by the chunk they cite, in order; groups larger than max_batch split evenly."""
    by_chunk: dict[str, list[dict]] = {}
    for r in flagged:
        by_chunk.setdefault(r["quote_chunk"], []).append(r)
    out = []
    for rows in by_chunk.values():
        n = -(-len(rows) // max_batch)
        size = -(-len(rows) // n)
        out += [rows[i:i + size] for i in range(0, len(rows), size)]
    return out


def run_document(s, llm, doc_id: str) -> dict:
    max_batch = int(s.agent_cfg("verifier").get("max_batch", 12))
    with db.connect(s) as conn:
        with conn.transaction():
            stats = run_checks(conn, doc_id)
        doc = conn.execute(q("documents.get"), {"doc_id": doc_id}).fetchone()
        flagged = conn.execute(q("verify.flagged"), {"doc_id": doc_id}).fetchall()
        chunks = {c["seq"]: c for c in conn.execute(q("chunks.texts_of_document"), {"doc_id": doc_id})}
        sents: dict[str, list[dict]] = {}
        for x in conn.execute(q("sentences.of_document"), {"doc_id": doc_id}):
            sents.setdefault(x["chunk_id"], []).append(x)

    def one(batch: list[dict]) -> list[str]:
        first = batch[0]
        chunk = {"chunk_id": first["quote_chunk"]}
        labels = {f"v{i}": r for i, r in enumerate(batch, 1)}
        with db.connect(s, autocommit=True) as conn:
            h = Harness(llm, Trace(conn), s.harness_cfg["max_observation_chars"], s.harness_cfg["max_thought_chars"])
            state = {"labels": list(labels),
                     "entities": {e for r in batch for e in (r["subj_entity"], r["obj_entity"])},
                     "neighbors": {k: v for k, v in {"previous": chunks.get(first["seq"] - 1),
                                                     "next": chunks.get(first["seq"] + 1)}.items() if v}}
            key = f"{first['quote_chunk']}|{batch[0]['relation_id']}..{batch[-1]['relation_id']}"
            res = h.run(make_spec(s, conn), key, task_text(doc, chunk, sents.get(first["quote_chunk"], []), batch),
                        state)
            got = {v.label: v for v in res.answer.verdicts} if res.answer else {}
            out = []
            with conn.transaction():
                for lab, r in labels.items():
                    v = got.get(lab) or LabelVerdict(label=lab, verdict="REJECT",
                                                     rationale=f"agent {res.status}: {res.reason}")
                    conn.execute(q("verification.upsert"), {"relation_id": r["relation_id"], "verdict": v.verdict,
                                                            "rationale": v.rationale,
                                                            "agent_run_id": res.agent_run_id})
                    conn.execute(q("relations.set_verdict"), {
                        "status": "ACCEPTED" if v.verdict == "ACCEPT" else "REJECTED",
                        "reject_reason": None if v.verdict == "ACCEPT" else "verifier",
                        "relation_id": r["relation_id"], "verifier_run_id": res.agent_run_id})
                    out.append(v.verdict)
            return out

    workers = max(1, getattr(llm, "concurrency", 1))
    work = batches(flagged, max_batch)
    stats["verifier_tasks"] = len(work)
    with ThreadPoolExecutor(workers) as pool:
        for verdicts in pool.map(in_context(one), work):
            for v in verdicts:
                stats[f"verifier:{v}"] = stats.get(f"verifier:{v}", 0) + 1
    return dict(stats)
