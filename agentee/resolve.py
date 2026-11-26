"""Stage 3, resolution: mentions -> entities. Rules first (code), the resolver agent only for real ambiguity.

Rules, which no agent can override:
1. issuer anchor: in a document, the issuer's self-references and its own aliases -> the issuer entity;
2. exact alias: same layer, named entities, normalised name -> SAME;
3. generic technical terms: matched by name within the same document only, never to a named entity;
4. candidates: trigram (pg_trgm) + bge-m3 cosine over named entities of the same layer (issuer registry
   included). No candidate -> DIFFERENT, without a model call.

Resolver agent. Decides SAME(entity_id) / DIFFERENT / NOT_A_PRIMITIVE for one group of identical mentions.
The task carries the profiles of the top `inline_profiles` candidates (work plan §4.7, C4), so most decisions take
one call. Tools: get_entity_profile (other candidates, search results), search_entities. Guards: SAME only on an
entity whose profile is in the task or was opened in it, a named entity of the same layer. No UNRESOLVED: when unsure, DIFFERENT with low_confidence.
Documents are resolved one at a time, in date order, so the registry grows deterministically.
"""
from __future__ import annotations

import collections
import re
import threading
import uuid
from typing import Literal

from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from agentee import db
from agentee.agent import AgentSpec, Harness, Tool, ToolError, Trace
from agentee.queries import q
from agentee.text import norm_name, norm_text

# ------------------------------------------------------------------ embeddings
_EMB: dict[str, object] = {}
_EMB_LOCK = threading.Lock()


def embed(s, texts: list[str]):
    """Vectors from the profile's embedding model (config: profiles.<p>.embedding; work plan A4)."""
    m = s.embedding_model
    with _EMB_LOCK:
        if m["model_id"] not in _EMB:
            from sentence_transformers import SentenceTransformer
            _EMB[m["model_id"]] = SentenceTransformer(m["repo"])
        return _EMB[m["model_id"]].encode(texts, normalize_embeddings=True, convert_to_numpy=True)


# ------------------------------------------------------------------ registry helpers
def new_entity(conn, s, layer: str, cls: str, name: str, naming: str, scope_doc: str | None) -> str:
    eid = f"{layer}_{uuid.uuid4().hex[:10]}"
    vec = embed(s, [name])[0] if naming == "named" else None
    conn.execute(q("entities.insert"), {"entity_id": eid, "layer": layer, "cls": cls, "name": name, "naming": naming,
                                        "scope_doc_id": scope_doc, "embedding": vec,
                                        "embedding_model_id": s.embedding_model["model_id"] if vec is not None else None})
    return eid


def add_aliases(conn, eid: str, layer: str, surfaces: set[str]) -> None:
    for a in surfaces:
        conn.execute(q("aliases.insert"), {"entity_id": eid, "alias": a, "norm": norm_name(a, layer),
                                           "source": "mention"})


def candidates(conn, s, layer: str, text: str, exclude_scope: bool = True) -> list[dict]:
    rc = s.raw["resolution"]
    norm = norm_name(text, layer)
    vec = embed(s, [text])[0]
    rows = conn.execute(q("entities.candidates"), {"norm": norm, "layer": layer, "vec": vec}).fetchall()
    out = [r for r in rows if r["trigram"] >= rc["trigram_threshold"] or (r["cosine"] or 0) >= rc["cosine_threshold"]]
    out.sort(key=lambda r: max(r["trigram"], r["cosine"] or 0), reverse=True)
    return [{**r, "trigram": round(float(r["trigram"]), 3), "cosine": round(float(r["cosine"] or 0), 3)}
            for r in out[:rc["max_candidates"]]]


def profile(conn, eid: str) -> dict | None:
    e = conn.execute(q("entities.profile_core"), {"entity_id": eid}).fetchone()
    if e is None:
        return None
    aliases = [r["alias"] for r in conn.execute(q("entities.aliases_sample"), {"entity_id": eid})]
    seen = conn.execute(q("entities.seen_in"), {"entity_id": eid}).fetchall()
    rels = conn.execute(q("entities.relation_counts"), {"entity_id": eid}).fetchall()
    return {**{k: v for k, v in e.items() if v not in (None, False)}, "aliases": aliases,
            "seen_in": [{"doc": r["doc_id"], "context": context(r["chunk"], r["text"])} for r in seen],
            "relations": {r["predicate"]: r["n"] for r in rels}}


def context(chunk_text: str, surface: str, width: int = 220) -> str:
    t = re.sub(r"\s+", " ", chunk_text)
    i = norm_text(t).find(norm_text(surface))
    if i < 0:
        return t[: 2 * width]
    return ("…" if i > width else "") + t[max(0, i - width): i + len(surface) + width] + "…"


# ------------------------------------------------------------------ agent
class ProfileArgs(BaseModel):
    entity_id: str = Field(description="id of an entity from the candidates or a search")


class SearchArgs(BaseModel):
    query: str = Field(description="a name or alias to look for")


class Decision(BaseModel):
    decision: Literal["SAME", "DIFFERENT", "NOT_A_PRIMITIVE"]
    entity_id: str | None = Field(description="the existing entity for SAME; null otherwise")
    low_confidence: bool
    rationale: str = Field(description="one or two sentences", json_schema_extra={"maxLength": 300})
    note: str | None = Field(default=None, description="optional audit note, e.g. 'brand of Renault Group'")


SYSTEM = """You are the resolver agent of an economic-ecosystem knowledge-graph pipeline. You decide whether a
mention found in a document denotes an entity already in the registry, a new entity, or no primitive at all.

Decisions:
- SAME(entity_id): the mention denotes exactly that existing entity (same firm, institution, person or the same
  named technical item). Spelling, language (French/English), legal form (S.A., SE, Group) and abbreviations may
  differ. The profiles of the closest candidates are in the task; open any other entity's profile
  (get_entity_profile) before deciding SAME on it.
- DIFFERENT: a new entity. Related is not the same: a brand and its parent group, a subsidiary and its parent,
  a product and its product line, two models of one family are DIFFERENT entities. You may record the relation
  in `note` for audit (it is not a graph relation).
- NOT_A_PRIMITIVE: the mention is not an ontology primitive at all, e.g. a goal, strategy, financial figure,
  sales activity, slogan or bare verb taken for a technical primitive, or a vague group of actors taken for an
  organization.
When the evidence stays insufficient, choose DIFFERENT with low_confidence = true. Decide quickly: the profiles in
the task are usually enough to answer at once."""


def make_spec(s, conn) -> AgentSpec:
    cfg = s.agent_cfg("resolver")

    def get_profile(args: ProfileArgs, state: dict):
        p = profile(conn, args.entity_id)
        if p is None:
            raise ToolError(f"no entity {args.entity_id}")
        state["viewed"].add(args.entity_id)
        return p

    def search(args: SearchArgs, state: dict):
        if not args.query.strip():
            raise ToolError("empty query")
        return candidates(conn, s, state["layer"], args.query) or "no entity found"

    def check(ans: Decision, state: dict) -> str | None:
        if ans.decision != "SAME":
            return None
        if not ans.entity_id:
            return "SAME needs an entity_id"
        if ans.entity_id not in state["viewed"]:
            return f"open the profile of {ans.entity_id} (get_entity_profile) before deciding SAME"
        e = conn.execute(q("entities.layer_naming"), {"entity_id": ans.entity_id}).fetchone()
        if e is None or e["layer"] != state["layer"]:
            return "SAME must point to an entity of the same layer"
        if e["naming"] != "named":
            return "a named mention cannot be SAME as a generic term"
        return None

    def fallback(state: dict):
        return Decision(decision="DIFFERENT", entity_id=None, low_confidence=True,
                        rationale="step limit reached without a decision")

    return AgentSpec(
        name="resolver", system=SYSTEM,
        tools=(Tool("get_entity_profile", "Profile of an entity: class, identifiers, aliases, where it was seen "
                    "(with context), relation counts.", ProfileArgs, get_profile),
               Tool("search_entities", "Search the registry (same layer) by name, with trigram and multilingual "
                    "embedding scores.", SearchArgs, search)),
        final_schema=Decision, effort=cfg["effort"], max_steps=cfg["max_steps"], check_final=check,
        fallback=fallback, final_hint="the decision")


def profile_lines(p: dict) -> str:
    """A compact profile under its candidate line (aliases, note, where seen, relation counts)."""
    out = []
    if p.get("aliases"):
        out.append("    aliases: " + "; ".join(p["aliases"][:8]))
    if p.get("lei") or p.get("isin"):
        out.append("    ids: " + ", ".join(f"{k.upper()} {p[k]}" for k in ("lei", "isin") if p.get(k)))
    if p.get("profile_note"):
        out.append(f"    note: {p['profile_note'][:200]}")
    for x in p.get("seen_in", [])[:2]:
        out.append(f"    seen in {x['doc']}: {x['context'][:240]}")
    if p.get("relations"):
        out.append("    relations: " + ", ".join(f"{k} {v}" for k, v in p["relations"].items()))
    return "\n".join(out)


def task_text(doc: dict, group: dict, cands: list[dict], profiles: dict | None = None) -> str:
    profiles = profiles or {}
    ctx = "\n".join(f"- {c}" for c in group["contexts"][:2])
    cl = "\n".join(f"- {c['entity_id']}: {c['name']} [{c['cls']}{', issuer' if c['is_issuer'] else ''}] "
                   f"(trigram {c['trigram']}, cosine {c['cosine']})"
                   + (f"  PROFILE\n{profile_lines(profiles[c['entity_id']])}" if c["entity_id"] in profiles else "")
                   for c in cands)
    return f"""DOCUMENT {doc['doc_id']} — issuer {doc['keyword_search']}, published {doc['published_at']:%Y-%m-%d}
Title: {doc['description']}

MENTION: {' / '.join(sorted(group['surfaces']))}
Layer: {'organizational' if group['layer'] == 'org' else 'technical'} · class: {group['cls']} · {group['naming']}
Context:
{ctx}

CANDIDATES (registry entities with similar names; the closest with their profile):
{cl}

Decide SAME, DIFFERENT or NOT_A_PRIMITIVE."""


# ------------------------------------------------------------------ stage
def run_document(s, llm, doc_id: str) -> dict:
    with db.connect(s) as conn:
        doc = conn.execute(q("documents.get"), {"doc_id": doc_id}).fetchone()
        rows = conn.execute(q("mentions.unresolved_of_document"), {"doc_id": doc_id}).fetchall()
        issuer = f"iss:{doc['lei'] or doc['isin']}" if (doc["lei"] or doc["isin"]) else None
        if issuer and not conn.execute(q("entities.exists"), {"entity_id": issuer}).fetchone():
            issuer = None
        issuer_norms = {r["norm"] for r in conn.execute(q("aliases.norms_of_entity"), {"entity_id": issuer})} \
            if issuer else set()

        groups: dict[str, dict] = {}
        for m in rows:
            norm = norm_name(m["text"], m["layer"])
            if m["issuer_ref"] and m["layer"] == "org" and issuer:
                key = "org|@issuer"
            else:
                key = f"{m['layer']}|{m['naming']}|{norm}"
            g = groups.setdefault(key, {"key": key, "layer": m["layer"], "naming": m["naming"], "norm": norm,
                                        "mentions": [], "surfaces": set(), "classes": collections.Counter(),
                                        "contexts": [], "issuer_ref": key == "org|@issuer"})
            g["mentions"].append(m["mention_id"])
            g["surfaces"].add(m["text"])
            g["classes"][m["cls"]] += 1
            if len(g["contexts"]) < 2:
                g["contexts"].append(context(m["chunk_text"], m["text"]))
        for g in groups.values():
            g["cls"] = g["classes"].most_common(1)[0][0]

        stats = collections.Counter()
        conn.commit()  # end the read transaction: each group below commits on its own (resumable)
        with db.connect(s, autocommit=True) as tconn:
            harness = Harness(llm, Trace(tconn), s.harness_cfg["max_observation_chars"],
                              s.harness_cfg["max_thought_chars"])
            spec = make_spec(s, conn)
            for g in groups.values():
                with conn.transaction():
                    decision, eid, rule, cands, low, why, rid, note = resolve_group(conn, s, harness, spec, doc, g,
                                                                                     issuer, issuer_norms)
                    if decision == "SAME" and eid and not g["issuer_ref"]:  # self-references ("le Groupe") are not aliases
                        add_aliases(conn, eid, g["layer"], g["surfaces"])
                        if note:
                            conn.execute(q("entities.append_note"), {"note": note[:200], "entity_id": eid})
                    conn.execute(q("resolution.upsert"), {
                        "doc_id": doc_id, "group_key": g["key"], "mention_ids": g["mentions"], "decision": decision,
                        "entity_id": eid, "rule": rule, "candidates": Jsonb(cands), "low_confidence": low,
                        "rationale": why, "agent_run_id": rid})
                    conn.execute(q("mentions.set_resolution"), {
                        "entity_id": eid if decision != "NOT_A_PRIMITIVE" else None, "resolution": decision,
                        "mention_ids": g["mentions"]})
                stats[f"{decision}:{rule}"] += 1
        # relations take the entities of their mentions
        conn.execute(q("relations.set_entities_of_document"), {"doc_id": doc_id})
        conn.commit()
    return {"groups": len(groups), **stats}


def resolve_group(conn, s, harness, spec, doc, g, issuer, issuer_norms):
    """-> decision, entity_id, rule, candidates, low_confidence, rationale, agent_run_id, note"""
    layer, surfaces = g["layer"], g["surfaces"]
    first = sorted(surfaces, key=len)[0]
    # 1. issuer anchor
    if issuer and (g["issuer_ref"] or (layer == "org" and g["norm"] in issuer_norms)):
        return "SAME", issuer, "issuer_anchor", [], False, None, None, None
    # 3. generic technical terms: same document only
    if layer == "tech" and g["naming"] == "generic":
        row = conn.execute(q("entities.generic_in_document"), {"doc_id": doc["doc_id"], "norm": g["norm"]}).fetchone()
        if row:
            return "SAME", row["entity_id"], "generic_same_doc", [], False, None, None, None
        eid = new_entity(conn, s, layer, g["cls"], first, "generic", doc["doc_id"])
        add_aliases(conn, eid, layer, surfaces)
        return "DIFFERENT", eid, "generic_new", [], False, None, None, None
    # 2. exact alias
    rows = conn.execute(q("entities.named_by_alias"), {"layer": layer, "norm": g["norm"]}).fetchall()
    if len(rows) == 1:
        return "SAME", rows[0]["entity_id"], "exact_alias", [], False, None, None, None
    # 4. candidates
    cands = candidates(conn, s, layer, first)
    if not cands:
        eid = new_entity(conn, s, layer, g["cls"], first, "named", None)
        add_aliases(conn, eid, layer, surfaces)
        return "DIFFERENT", eid, "no_candidate", [], False, None, None, None
    n_inline = int(s.agent_cfg("resolver").get("inline_profiles", 3))
    profiles = {c["entity_id"]: p for c in cands[:n_inline] if (p := profile(conn, c["entity_id"])) is not None}
    state = {"layer": layer, "viewed": set(profiles)}            # inline profiles count as opened
    res = harness.run(spec, f"{doc['doc_id']}|{g['key']}", task_text(doc, g, cands, profiles), state)
    ans = res.answer or Decision(decision="DIFFERENT", entity_id=None, low_confidence=True,
                                 rationale=f"agent {res.status}: {res.reason}")
    cands_j = [{k: (float(v) if k in ("trigram", "cosine") else v) for k, v in c.items()} for c in cands]
    if ans.decision == "SAME":
        return "SAME", ans.entity_id, "agent", cands_j, ans.low_confidence, ans.rationale, res.agent_run_id, ans.note
    if ans.decision == "NOT_A_PRIMITIVE":
        return "NOT_A_PRIMITIVE", None, "agent", cands_j, ans.low_confidence, ans.rationale, res.agent_run_id, None
    eid = new_entity(conn, s, layer, g["cls"], first, "named", None)
    add_aliases(conn, eid, layer, surfaces)
    if ans.note:
        conn.execute(q("entities.set_note"), {"note": ans.note[:200], "entity_id": eid})
    return "DIFFERENT", eid, "agent", cands_j, ans.low_confidence, ans.rationale, res.agent_run_id, None
