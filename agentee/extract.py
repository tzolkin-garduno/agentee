"""Stage 2 (v0.2), the extractor agent: one task per selected chunk; mentions and relation drafts citing sentence ids.

Work plan §4.5 (C1, C2):
- The passage is shown as numbered sentences [s1] [s2] … (stored at ingest). The agent cites a sentence id for each
  mention and 1–3 sentence ids for each relation; it copies no quote. Code rebuilds each quote from the chunk text
  and locates each mention in its sentence (exact, then case/accent-insensitive, then fuzzy ≥ 90 with the text
  snapped to the source span), storing char offsets.
- Code repairs before anything is refused: wrong sentence id, endpoint written as surface text instead of id,
  controls written in the wrong direction (swapped), non-technical terms and duplicates dropped. Every repair is
  logged in extraction_repairs.
- Patch step, at most once: when, after repair, more than `patch_threshold` of the items are still invalid and at
  least 3 are, the agent receives only the faulty items with the reasons and returns corrected or new items. What
  is still invalid after that is dropped and logged. No full resubmission (v0.1 regenerated 46% of its answers).
- Evidence lies in the passage: read_neighbor gives context only (decision A11); nothing is cited from a neighbour.
Classes, predicates and signatures come from the profile's ontology file (A10).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model
from rapidfuzz import fuzz

from agentee import db
from agentee.agent import AgentSpec, Harness, Tool, ToolError, Trace
from agentee.ontology import Terms, ontology_text, terms
from agentee.queries import q
from agentee.work import doing
from agentee.text import norm_name, quote_hash, strip_accents

NON_TECHNICAL = {norm_name(x, "tech") for x in [
    "chiffre d'affaires", "revenue", "revenus", "marge", "marge opérationnelle", "résultat", "résultat net",
    "stratégie", "strategy", "objectif", "objectifs", "ventes", "sales", "croissance", "performance",
    "cash flow", "free cash flow", "flux de trésorerie", "dividende", "dividend", "actions", "capital",
    "droits de vote", "guidance", "perspectives", "rentabilité", "réduction des coûts", "cost reduction"]}
FUZZY_MIN = 90
MAX_SIDS = 3


# ------------------------------------------------------------------ answer schemas (from the ontology terms)
@dataclass(frozen=True)
class Schemas:
    Mention: type[BaseModel]
    Relation: type[BaseModel]
    Extraction: type[BaseModel]
    Patch: type[BaseModel]


@lru_cache(maxsize=4)
def schemas(t: Terms) -> Schemas:
    closed = ConfigDict(extra="forbid")
    mention = create_model(
        "MentionOut", __config__=closed,
        id=(str, Field(description="Local id: m1, m2, ...")),
        text=(str, Field(description="The mention exactly as written in the sentence")),
        sid=(int, Field(description="Number of the sentence where it appears (the n of [sn])", ge=1)),
        cls=(Literal[t.classes], Field(description="Ontology class")),
        naming=(Literal["named", "generic"],
                Field(description="named: an identifiable item or actor; generic: a common technical term")),
        issuer_ref=(bool, Field(description="true only if the mention denotes the issuer of the document (its name, "
                                            "'le Groupe', 'nous', 'la Société')")))
    relation = create_model(
        "RelationOut", __config__=closed,
        predicate=(Literal[t.predicates], ...),
        subject=(str, Field(description="Mention id of the subject")),
        object=(str, Field(description="Mention id of the object")),
        sids=(list[int], Field(description="The 1 to 3 sentence numbers that state the relation",
                               min_length=1, max_length=MAX_SIDS)))
    extraction = create_model("Extraction", __config__=closed, mentions=(list[mention], ...),
                              relations=(list[relation], ...))
    patch = create_model(
        "Patch", __config__=closed,
        mentions=(list[mention], Field(description="Corrected or new mentions (same id replaces); omit to drop")),
        relations=(list[relation], Field(description="Corrected relations replacing the faulty ones; omit to drop")))
    return Schemas(mention, relation, extraction, patch)


class NeighborArgs(BaseModel):
    direction: Literal["previous", "next"] = Field(description="previous or next chunk")


SYSTEM = """You are the extractor agent of an economic-ecosystem knowledge-graph pipeline. You read one passage of
a French or English corporate publication, given as numbered sentences [s1] [s2] …, and extract (1) the mentions of
organizational and technical primitives and (2) the relations the passage states between them, following the
ontology below exactly.

{ontology}

WHAT TO RETURN
- mentions: every organizational primitive ({org}) and technical primitive ({tech}) mentioned in the passage, each
  once per distinct surface form, with a unique id (m1, m2, …). `text` is copied exactly from the sentence; `sid` is
  the number of that sentence. `naming` is "named" for an identifiable item or actor and "generic" for a common
  technical term. Organizational primitives are always named. Set `issuer_ref` when the mention denotes the issuer
  of the document (given in the task), including self-references such as "le Groupe", "nous", "la Société".
- relations: {preds}, only when the passage states or describes them. `subject` and `object` are mention ids from
  your mentions list, never names. `sids` are the 1 to 3 sentence numbers that state the relation; both mentions
  appear in them. Do not copy any quote: the sentences are the evidence.
- controls goes from the organizational primitive to the technical one.
- Evidence lies in the passage only. You may read the previous or next chunk for context (who "il" or "the
  company" is, a sentence cut at the edge), but cite only sentences of the passage.
- Return empty lists when the passage holds nothing relevant (legal notices, financial figures only)."""

PATCH_TASK = """Your answer for passage {chunk_id} had problems the code could not repair. Fix them.

{passage}

MENTIONS ALREADY ACCEPTED (reference them by id; do not repeat them):
{valid}

PROBLEMS:
{problems}

Return only corrected or new mentions (a mention with an existing id replaces it) and the corrected relations that
replace the faulty ones. Omit an item to drop it. Use only sentence numbers of this passage."""


def system_text(s) -> str:
    t = terms(str(s.ontology_path))
    sig = ", ".join(f"{p} ({'organizational' if a == 'org' else 'technical'} -> "
                    f"{'organizational' if b == 'org' else 'technical'})" for p, (a, b) in t.signature.items())
    return SYSTEM.format(ontology=ontology_text(str(s.ontology_path)), org=", ".join(t.org_classes),
                         tech=", ".join(t.tech_classes), preds=sig)


def make_specs(s) -> tuple[AgentSpec, AgentSpec]:
    """(extraction spec, patch spec): same agent, same model, same system text; different answer schema."""
    cfg = s.agent_cfg("extractor")
    sc = schemas(terms(str(s.ontology_path)))

    def read_neighbor(args: NeighborArgs, state: dict) -> str:
        nb = state["neighbors"].get(args.direction)
        if nb is None:
            raise ToolError(f"there is no {args.direction} chunk")
        return f"{nb['chunk_id']} (context only, cite nothing from it):\n{nb['text']}"

    tool = Tool("read_neighbor", "Read the previous or next chunk of the document for context, when a sentence is "
                "cut or the passage refers to something stated just before or after.", NeighborArgs, read_neighbor)
    system = system_text(s)
    main = AgentSpec(name="extractor", system=system, tools=(tool,), final_schema=sc.Extraction,
                     effort=cfg["effort"], max_steps=cfg["max_steps"], final_hint="the mentions and relations")
    patch = AgentSpec(name="extractor", system=system, tools=(), final_schema=sc.Patch, effort=cfg["effort"],
                      max_steps=2, final_hint="the corrected items")
    return main, patch


# ------------------------------------------------------------------ passage and task
def passage_text(chunk: dict, sentences: list[dict]) -> str:
    lines = "\n".join(f"[s{x['sid']}] {x['text']}" for x in sentences)
    return (f"PASSAGE {chunk['chunk_id']} (pages {chunk['page_start']}-{chunk['page_end']}; "
            f"section: {chunk['section_path'] or '-'})\n<<<\n{lines}\n>>>")


def task_text(doc: dict, chunk: dict, sentences: list[dict]) -> str:
    ids = ", ".join(f"{k} {doc[k]}" for k in ("lei", "isin") if doc.get(k))
    return f"""DOCUMENT {doc['doc_id']}
Issuer: {doc['keyword_search']} ({ids or 'no identifier'})
Published: {doc['published_at']:%Y-%m-%d} · Type: {doc['info_type']} · Language: {doc['language']}
Title: {doc['description']}

{passage_text(chunk, sentences)}
Extract the mentions and relations of this passage."""


# ------------------------------------------------------------------ repair (code)
def _folded(s: str) -> tuple[str, list[int]]:
    """Case- and accent-folded text with, for each folded character, its index in the original."""
    out, idx = [], []
    for i, ch in enumerate(s):
        for f in strip_accents(ch).casefold():
            out.append(f)
            idx.append(i)
    return "".join(out), idx


def locate(text: str, sid: int, sentences: dict[int, dict]) -> tuple[int, int, int, str] | None:
    """(sid, char_start, char_end, source text) of a mention in the chunk, or None. Its own sentence first."""
    text = text.strip()
    if not text:
        return None
    order = ([sid] if sid in sentences else []) + [k for k in sentences if k != sid]
    for k in order:                                               # 1 exact
        i = sentences[k]["text"].find(text)
        if i >= 0:
            a = sentences[k]["char_start"] + i
            return k, a, a + len(text), text
    ft, _ = _folded(text)
    for k in order:                                               # 2 case and accents
        fs, idx = _folded(sentences[k]["text"])
        i = fs.find(ft)
        if i >= 0 and ft:
            lo, hi = idx[i], idx[i + len(ft) - 1] + 1
            a = sentences[k]["char_start"]
            return k, a + lo, a + hi, sentences[k]["text"][lo:hi]
    if len(text) >= 4:                                            # 3 fuzzy, snapped to the source span
        best = None
        for k in order:
            al = fuzz.partial_ratio_alignment(text, sentences[k]["text"], score_cutoff=FUZZY_MIN)
            if al and (best is None or al.score > best[1].score):
                best = (k, al)
        if best:
            k, al = best
            src = sentences[k]["text"][al.dest_start:al.dest_end].strip()
            if src:
                lo = sentences[k]["text"].index(src, al.dest_start)
                a = sentences[k]["char_start"] + lo
                return k, a, a + len(src), src
    return None


@dataclass
class Repaired:
    mentions: dict = field(default_factory=dict)       # id -> dict(text, sid, char_start, char_end, cls, naming, ...)
    relations: list = field(default_factory=list)      # dicts: predicate, subject, object, sids
    problems: list = field(default_factory=list)       # (item label, reason)
    repairs: list = field(default_factory=list)        # (item, kind, detail)
    n_items: int = 0


def repair(ans, sentences: dict[int, dict], t: Terms) -> Repaired:
    out = Repaired(n_items=len(ans.mentions) + len(ans.relations))
    seen_ids: set[str] = set()
    for m in ans.mentions:
        if m.id in seen_ids:
            out.problems.append((m.id, f"mention id {m.id} is used twice"))
            continue
        seen_ids.add(m.id)
        loc = locate(m.text, m.sid, sentences)
        if loc is None:
            out.problems.append((m.id, f"mention {m.id} {m.text!r} is not in the passage"))
            continue
        sid, a, b, src = loc
        if sid != m.sid:
            out.repairs.append((m.id, "sid_fixed", f"s{m.sid} -> s{sid}"))
        if src != m.text:
            out.repairs.append((m.id, "snap_mention", f"{m.text!r} -> {src!r}"))
        layer = t.layer_of(m.cls)
        if layer == "org" and m.naming == "generic" and not m.issuer_ref:
            out.problems.append((m.id, f"mention {m.id} {src!r}: an organizational primitive must be an "
                                       f"identifiable, named actor"))
            continue
        if layer == "tech" and norm_name(src, "tech") in NON_TECHNICAL:
            out.repairs.append((m.id, "dropped_non_technical", src))
            continue
        out.mentions[m.id] = {"id": m.id, "text": src, "sid": sid, "char_start": a, "char_end": b, "cls": m.cls,
                              "layer": layer, "naming": "named" if layer == "org" else m.naming,
                              "issuer_ref": m.issuer_ref}

    by_surface: dict[str, list[str]] = {}
    for mid, m in out.mentions.items():
        by_surface.setdefault(_folded(m["text"])[0], []).append(mid)
    keys: set[tuple] = set()
    for i, r in enumerate(ans.relations, 1):
        label = f"r{i}"
        tag = f"relation {r.predicate}({r.subject}, {r.object})"
        ends = []
        for end in (r.subject, r.object):
            if end in out.mentions:
                ends.append(end)
            elif end in seen_ids:
                ends.append(None)
                out.problems.append((label, f"{tag}: mention {end} is invalid (see above)"))
            elif len(by_surface.get(_folded(end.strip())[0], [])) == 1:
                ends.append(by_surface[_folded(end.strip())[0]][0])
                out.repairs.append((label, "endpoint_by_surface", f"{end!r} -> {ends[-1]}"))
            else:
                ends.append(None)
                out.problems.append((label, f"{tag}: {end!r} is not a mention id"))
        if None in ends:
            continue
        subj, obj = ends
        if subj == obj:
            out.repairs.append((label, "dropped_self", tag))
            continue
        sl, ol = out.mentions[subj]["layer"], out.mentions[obj]["layer"]
        want = t.signature[r.predicate]
        if (sl, ol) != want:
            if (ol, sl) == want and r.predicate not in t.symmetric:
                subj, obj = obj, subj
                out.repairs.append((label, "swapped_endpoints", tag))
            else:
                out.problems.append((label, f"{tag}: {r.predicate} needs {want[0]} -> {want[1]}, got {sl} -> {ol}"))
                continue
        sids = sorted({k for k in r.sids if k in sentences})
        if len(sids) < len(set(r.sids)):
            out.repairs.append((label, "dropped_sids", f"{sorted(set(r.sids) - set(sids))}"))
        if not sids:
            out.problems.append((label, f"{tag}: cites no sentence of the passage"))
            continue
        a, b = subj, obj
        if r.predicate in t.symmetric and b < a:
            a, b = b, a
        if (r.predicate, a, b) in keys:
            out.repairs.append((label, "dropped_duplicate", tag))
            continue
        keys.add((r.predicate, a, b))
        out.relations.append({"label": label, "predicate": r.predicate, "subject": subj, "object": obj, "sids": sids})
    return out


def needs_patch(r: Repaired, threshold: float) -> bool:
    return len(r.problems) >= 3 and len(r.problems) / max(1, r.n_items) > threshold


def patch_task(chunk: dict, sentences: list[dict], r: Repaired) -> str:
    valid = "\n".join(f"- {m['id']}: {m['text']!r} [{m['cls']}, s{m['sid']}]" for m in r.mentions.values()) or "- (none)"
    probs = "\n".join(f"- {reason}" for _, reason in r.problems)
    return PATCH_TASK.format(chunk_id=chunk["chunk_id"], passage=passage_text(chunk, sentences), valid=valid,
                             problems=probs)


def merge(ans, patch, r: Repaired, sc: Schemas):
    """The answer to repair again: accepted mentions + patch mentions (same id replaces), accepted relations + patch
    relations."""
    mentions = {mid: sc.Mention(id=mid, text=m["text"], sid=m["sid"], cls=m["cls"], naming=m["naming"],
                                issuer_ref=m["issuer_ref"]) for mid, m in r.mentions.items()}
    for m in patch.mentions:
        mentions[m.id] = m
    rels = [sc.Relation(predicate=x["predicate"], subject=x["subject"], object=x["object"], sids=x["sids"])
            for x in r.relations] + list(patch.relations)
    return sc.Extraction(mentions=list(mentions.values()), relations=rels)


def build_quote(text: str, sids: list[int], sentences: dict[int, dict]) -> str:
    """The chunk text of the cited sentences; consecutive ones as one span, gaps as ' ... '."""
    runs, cur = [], [sids[0]]
    for k in sids[1:]:
        if k == cur[-1] + 1:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)
    return " ... ".join(text[sentences[r[0]]["char_start"]:sentences[r[-1]]["char_end"]] for r in runs)


# ------------------------------------------------------------------ save
def save(conn, doc: dict, chunk: dict, r: Repaired | None, run_id: str | None, patch_run_id: str | None,
         sentences: dict[int, dict], first: Repaired | None = None) -> dict:
    """`first`: the repair pass before the patch, when there was one (its repairs are logged under the main run)."""
    cid = chunk["chunk_id"]
    conn.execute(q("relations.delete_chunk"), {"chunk_id": cid})
    conn.execute(q("mentions.delete_chunk"), {"chunk_id": cid})
    conn.execute(q("repairs.delete_chunk"), {"chunk_id": cid})
    if r is None:
        conn.execute(q("chunks.set_status"), {"status": "FAILED", "chunk_id": cid})
        return {"mentions": 0, "relations": 0, "dropped": 0, "failed": 1, "patched": 0, "repairs": 0}
    for m in r.mentions.values():
        conn.execute(q("mentions.insert"), {
            "mention_id": f"{cid}:{m['id']}", "chunk_id": cid, "doc_id": doc["doc_id"], "text": m["text"],
            "sid": m["sid"], "char_start": m["char_start"], "char_end": m["char_end"], "layer": m["layer"],
            "cls": m["cls"], "naming": m["naming"], "issuer_ref": m["issuer_ref"], "extractor_run_id": run_id})
    for i, x in enumerate(r.relations, 1):
        quote = build_quote(chunk["text"], x["sids"], sentences)
        conn.execute(q("relations.insert"), {
            "relation_id": f"{cid}:r{i}", "doc_id": doc["doc_id"], "chunk_id": cid, "predicate": x["predicate"],
            "subj_mention": f"{cid}:{x['subject']}", "obj_mention": f"{cid}:{x['object']}", "sids": x["sids"],
            "quote": quote, "quote_hash": quote_hash(quote), "quote_chunk": cid, "extractor_run_id": run_id})
    log = []
    if first is not None:
        log += [(run_id, item, kind, detail) for item, kind, detail in first.repairs]
        log += [(run_id, item, "sent_to_patch", reason) for item, reason in first.problems]
    last_id = patch_run_id or run_id
    log += [(last_id, item, kind, detail) for item, kind, detail in r.repairs]
    log += [(last_id, item, "dropped", reason) for item, reason in r.problems]
    for rid, item, kind, detail in log:
        conn.execute(q("repairs.insert"), {"chunk_id": cid, "agent_run_id": rid, "item": item, "kind": kind,
                                           "detail": detail[:500]})
    conn.execute(q("chunks.set_status"), {"status": "EXTRACTED", "chunk_id": cid})
    return {"mentions": len(r.mentions), "relations": len(r.relations), "dropped": len(r.problems), "failed": 0,
            "patched": int(patch_run_id is not None), "repairs": len(r.repairs)}


# ------------------------------------------------------------------ stage
KEYS = ("mentions", "relations", "dropped", "failed", "patched", "repairs")


def load_document(conn, doc_id: str) -> tuple[dict, dict, dict]:
    """(document, chunks by seq, sentences by chunk id): what extracting any chunk of the document needs."""
    doc = conn.execute(q("documents.get"), {"doc_id": doc_id}).fetchone()
    chunks = conn.execute(q("chunks.of_document"), {"doc_id": doc_id}).fetchall()
    sents: dict[str, list] = {}
    for x in conn.execute(q("sentences.of_document"), {"doc_id": doc_id}):
        sents.setdefault(x["chunk_id"], []).append(x)
    return doc, {c["seq"]: c for c in chunks}, sents


class Extractor:
    """The extraction of one chunk (agent run, repair, patch, save), with the specs built once per run."""

    def __init__(self, s, llm):
        self.s, self.llm = s, llm
        self.main_spec, self.patch_spec = make_specs(s)
        self.t = terms(str(s.ontology_path))
        self.sc = schemas(self.t)
        self.threshold = float(s.agent_cfg("extractor").get("patch_threshold", 0.3))

    def chunk(self, doc: dict, by_seq: dict, sents: dict, chunk: dict) -> dict:
        s, t = self.s, self.t
        cid = chunk["chunk_id"]
        slist = sents.get(cid, [])
        smap = {x["sid"]: x for x in slist}
        with db.connect(s, autocommit=True) as conn:
            h = Harness(self.llm, Trace(conn), s.harness_cfg["max_observation_chars"], s.harness_cfg["max_thought_chars"])
            nb = {"previous": by_seq.get(chunk["seq"] - 1), "next": by_seq.get(chunk["seq"] + 1)}
            state = {"chunk_id": cid, "neighbors": {k: v for k, v in nb.items() if v}}
            res = h.run(self.main_spec, cid, task_text(doc, chunk, slist), state)
            r, first, patch_id = None, None, None
            if res.answer is not None:
                r = repair(res.answer, smap, t)
                if needs_patch(r, self.threshold):
                    pres = h.run(self.patch_spec, f"{cid}#patch", patch_task(chunk, slist, r), {})
                    patch_id = pres.agent_run_id
                    if pres.answer is not None:
                        first, r = r, repair(merge(res.answer, pres.answer, r, self.sc), smap, t)
            with conn.transaction():
                return save(conn, doc, chunk, r, res.agent_run_id, patch_id, smap, first)


def run_documents(s, llm, doc_ids: list[str]) -> dict[str, dict]:
    """Extract every selected chunk not done yet of the given documents (resumable), up to `concurrency` chunks in
    flight whatever their document. Returns per-document totals. (`cli run` uses the stage workers of
    agentee.pipeline instead; this is the direct path, used by tests and one-off calls.)"""
    ex = Extractor(s, llm)
    ctx, todo = {}, []
    with db.connect(s) as conn:
        for doc_id in doc_ids:
            ctx[doc_id] = load_document(conn, doc_id)
            todo += [(doc_id, c) for c in ctx[doc_id][1].values() if c["selected"] and c["status"] != "EXTRACTED"]

    def one(item) -> tuple[str, dict]:
        doc_id, chunk = item
        with doing(doc_id, "EXTRACT"):
            return doc_id, ex.chunk(*ctx[doc_id], chunk)

    totals = {d: {"chunks": 0, **{k: 0 for k in KEYS}} for d in doc_ids}
    workers = max(1, getattr(llm, "concurrency", 1))
    with ThreadPoolExecutor(workers) as pool:
        for doc_id, r in pool.map(one, todo):
            totals[doc_id]["chunks"] += 1
            for k in KEYS:
                totals[doc_id][k] += r[k]
    return totals


def run_document(s, llm, doc_id: str) -> dict:
    """Extract every selected chunk of one document that is not done yet (resumable)."""
    return run_documents(s, llm, [doc_id])[doc_id]
