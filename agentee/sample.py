"""Sampling (code only, no model): which chunks of a corpus the profile processes, within a chunk budget.

  1 Rules on documents: no PDF, dropped subtype (config sampling.drop_subtypes), empty kept text, garbled kept text
    (space ratio below sampling.min_space_ratio).
  2 Bilingual pairs: same issuer, same day, same subtype, one document in each language -> the document in
    sampling.prefer_language is kept (pairs matched by closest text length; an unmatched document is kept).
  3 Every chunk of the remaining documents (same chunker as ingest, so the chunk ids are the ones ingest creates)
    gets a score: its best bge-m3 cosine to the relation cues (sampling.cues).
  4 Allocation over issuer x year cells: each cell first gets its best min_per_cell chunks (all of them when smaller),
    then the rest of the budget goes to the best-scored chunks overall.

sampling.budget_chunks: all picks every candidate chunk: the whole corpus after the document rules (whole-corpus run).
With --subset-of <profile> (Test 2, Opus): the candidates are only the chunks that profile has already processed
(selected and EXTRACTED), and the default budget is sampling.test2_share of them (8%). The same allocation then spreads
them over the issuer x year cells. Run it after the Qwen run, or the share is taken of what is processed so far.
Results: tables sample_documents and sample_chunks of the profile; ingest then loads only documents with a picked
chunk and marks the other chunks selected = false (kept for read_neighbor, never extracted).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from tqdm import tqdm

from agentee import db
from agentee.config import Settings
from agentee.ingest import document_items, load_metadata, make_chunks
from agentee.queries import q


def allocate(chunks: list[dict], budget, min_per_cell: int) -> tuple[dict, int]:
    """Step 4, deterministic given the scores: each issuer x year cell gets its best `min_per_cell` chunks (fewer when
    the budget is small), then the rest of the budget goes to the best-scored chunks overall. Sets c["picked_by"]
    ("cell_minimum" or "score") on the picked chunks. budget "all" = every candidate chunk. Returns (cells, per_cell)."""
    if budget == "all":
        budget = len(chunks)
    cells = defaultdict(list)
    for c in chunks:
        cells[(c["issuer"], c["year"])].append(c)
    for v in cells.values():
        v.sort(key=lambda c: -c["score"])
    per_cell = min(min_per_cell, max(1, budget // max(1, len(cells))))
    first = sorted((c for v in cells.values() for c in v[:per_cell]), key=lambda c: -c["score"])[:budget]
    for c in first:
        c["picked_by"] = "cell_minimum"
    rest = sorted((c for c in chunks if "picked_by" not in c), key=lambda c: -c["score"])
    for c in rest[: max(0, budget - len(first))]:
        c["picked_by"] = "score"
    return cells, per_cell


def document_decision(s: Settings, m, keep: set[str], drop: set[str]) -> dict:
    """Rules 1 on one document: its sample row, with "chunks" (same chunker as ingest) when it is a candidate."""
    cfg, ic = s.raw["sampling"], s.raw["ingest"]
    d = {"doc_id": m.doc_id, "issuer": m.lei or m.isin, "year": m.published_at.year, "day": m.published_at.date(),
         "language": m.language, "info_type": m.info_type, "chars": 0, "decision": "candidate", "pair_of": None}
    pdf = s.documents_dir / f"{m.doc_id}.pdf"
    if not pdf.exists():
        d["decision"] = "no_pdf"
        return d
    if m.info_type in drop:
        d["decision"] = "dropped_type"
        return d
    items, _, _ = document_items(s, pdf, with_sha=False)
    text = "".join(it["text"] for it in items if it["label"] in keep)
    d["chars"] = len(text)
    if not text.strip():
        d["decision"] = "empty_text"
    elif text.count(" ") / len(text) < cfg["min_space_ratio"]:
        d["decision"] = "garbled_text"
    else:
        d["chunks"] = make_chunks(m.doc_id, items, keep, ic["chunk_target_chars"], ic["overlap_max_chars"])
    return d


def mark_pairs(docs: list[dict], prefer_language: str) -> None:
    """Rule 2: in each (issuer, day, subtype) group of candidates, a document not in prefer_language is a
    language_pair of the preferred document closest in text length (each preferred document pairs once)."""
    groups = defaultdict(list)
    for d in docs:
        if d["decision"] == "candidate":
            groups[(d["issuer"], d["day"], d["info_type"])].append(d)
    for g in groups.values():
        pref = [d for d in g if d["language"] == prefer_language]
        for other in sorted((d for d in g if d["language"] != prefer_language), key=lambda d: -d["chars"]):
            if not pref:
                break
            mate = min(pref, key=lambda p: abs(p["chars"] - other["chars"]) / max(p["chars"], other["chars"]))
            pref.remove(mate)
            other["decision"], other["pair_of"] = "language_pair", mate["doc_id"]


def run(s: Settings, budget: int | None = None, subset_of: str | None = None, rescore: bool = False) -> dict:
    cfg, ic = s.raw["sampling"], s.raw["ingest"]
    keep = set(ic["keep_labels"])
    with db.connect(s) as conn:
        if conn.execute(q("documents.count")).fetchone()["n"]:
            raise SystemExit(f"profile '{s.profile}' already has documents; the sample must come first "
                             "(reset --from all to sample again)")
        old = {} if rescore else {r["chunk_id"]: (r["chars"], r["score"]) for r in
                                  conn.execute(q("sample.chunk_scores"))}
        allowed = None
        if subset_of:
            allowed = {r["chunk_id"] for r in conn.execute(q("sample.source_extracted_chunks", source=subset_of))}
            if not allowed:
                raise SystemExit(f"profile '{subset_of}' has no processed chunk yet")
            budget = budget or max(1, round(cfg["test2_share"] * len(allowed)))
            if not rescore:   # same corpus, same chunker: reuse that profile's cue scores
                old |= {r["chunk_id"]: (r["chars"], r["score"])
                        for r in conn.execute(q("sample.source_chunk_scores", source=subset_of))}

    budget = budget or cfg["budget_chunks"]

    # 1 document rules, 2 bilingual pairs
    drop = set(cfg["drop_subtypes"])
    docs = [document_decision(s, m, keep, drop) for m in
            tqdm(sorted(load_metadata(s), key=lambda m: m.doc_id), desc="documents", unit="doc")]
    mark_pairs(docs, cfg["prefer_language"])
    chunks = []

    # 3 scores
    for d in docs:
        if d["decision"] == "candidate":
            for c in d["chunks"]:
                if allowed is None or c["chunk_id"] in allowed:
                    chunks.append({"chunk_id": c["chunk_id"], "doc_id": d["doc_id"], "issuer": d["issuer"],
                                   "year": d["year"], "chars": len(c["text"]), "text": c["text"]})
    todo = [c for c in chunks if old.get(c["chunk_id"], (None,))[0] != c["chars"]]
    for c in chunks:
        if old.get(c["chunk_id"], (None,))[0] == c["chars"]:
            c["score"] = old[c["chunk_id"]][1]
    if todo:
        from agentee.resolve import embed
        cues = embed(s, cfg["cues"])
        for i in tqdm(range(0, len(todo), 64), desc="scoring chunks", unit="batch"):
            part = todo[i:i + 64]
            sims = embed(s, [c["text"] for c in part]) @ cues.T
            for c, row in zip(part, sims):
                c["score"] = float(np.max(row))

    # 4 allocation
    cells, per_cell = allocate(chunks, budget, cfg["min_per_cell"])

    with db.connect(s) as conn:
        with conn.transaction():
            conn.execute(q("sample.delete_chunks"))
            conn.execute(q("sample.delete_documents"))
            with conn.cursor() as cur:
                cur.executemany(q("sample.document_insert"),
                                [{k: d[k] for k in ("doc_id", "issuer", "year", "language", "info_type", "chars",
                                                    "decision", "pair_of")} for d in docs])
                cur.executemany(q("sample.chunk_insert"),
                                [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "issuer": c["issuer"],
                                  "year": c["year"], "chars": c["chars"], "score": c["score"],
                                  "picked_by": c.get("picked_by"), "subset_of": subset_of} for c in chunks])
    picked = [c for c in chunks if c.get("picked_by")]
    decisions = defaultdict(int)
    for d in docs:
        decisions[d["decision"]] += 1
    return {"documents": dict(decisions), "candidate_chunks": len(chunks), "scored_now": len(todo),
            "cells": len(cells), "per_cell_minimum": per_cell, "picked_chunks": len(picked),
            "picked_documents": len({c["doc_id"] for c in picked}),
            "picked_by": {k: sum(c.get("picked_by") == k for c in chunks) for k in ("cell_minimum", "score")}}


def run_test(s: Settings, source: str, num_chunks: int, extend: bool = False, wave: int | None = None) -> dict:
    """Test sample: whole documents of `source`'s sample, at most `num_chunks` picked chunks. Documents are taken in a
    fixed order, round-robin over the issuer x year cells (each cell's documents by best chunk score); a document that
    would pass `num_chunks` is skipped. With extend (restart.sh --resume), the documents already in the test sample
    are kept and counted first, and only new documents are added, so nothing processed is redone; when they already
    reach `num_chunks`, nothing is added. Without extend, the profile must have no documents. With `wave` (corpus
    waves, W6), new documents come from that wave of `source`'s sample only and `num_chunks` counts that wave's
    chunks: `--wave 2 --extend --num-chunks 25` adds about 25 wave-2 chunks to the test, keeping everything else.
    Test rows keep their source row's wave and issuer class."""
    with db.connect(s) as conn:
        src = conn.execute(q("sample.source_picked", source=source)).fetchall()
        if not src:
            raise SystemExit(f"profile '{source}' has no sample; run its sample first")
        has_docs = conn.execute(q("documents.count")).fetchone()["n"]
        if has_docs and not extend:
            raise SystemExit(f"profile '{s.profile}' already has documents; reset it first, or extend (--resume)")
        kept = {r["doc_id"] for r in conn.execute(q("sample.picked_documents"))} if extend else set()

    by_doc_all = defaultdict(list)
    for r in src:
        by_doc_all[r["doc_id"]].append(r)
    if wave is not None and not any(r["wave"] == wave for r in src):
        raise SystemExit(f"profile '{source}' has no sample for wave {wave}; run its sample --wave {wave} first")
    by_doc = {d: rows for d, rows in by_doc_all.items() if wave is None or rows[0]["wave"] == wave}
    cells = defaultdict(list)
    for d, rows in by_doc.items():
        cells[(rows[0]["year"], rows[0]["issuer"] or "")].append(d)
    for v in cells.values():
        v.sort(key=lambda d: (-max(r["score"] for r in by_doc[d]), d))
    order, i = [], 0
    while len(order) < len(by_doc):
        for c in sorted(cells):
            if i < len(cells[c]):
                order.append(cells[c][i])
        i += 1
    chosen = set(kept)
    n = sum(len(by_doc[d]) for d in chosen if d in by_doc)
    for d in order:
        if n >= num_chunks:
            break
        if d not in chosen and n + len(by_doc[d]) <= num_chunks:
            chosen.add(d)
            n += len(by_doc[d])

    with db.connect(s) as conn:
        with conn.transaction():
            conn.execute(q("sample.delete_chunks"))
            conn.execute(q("sample.delete_documents"))
            with conn.cursor() as cur:
                rows0 = {d: by_doc_all[d][0] for d in chosen}
                cur.executemany(q("sample.document_upsert_wave"),
                                [{"doc_id": d, "issuer": r["issuer"], "year": r["year"], "language": r["language"],
                                  "info_type": r["info_type"], "chars": r["doc_chars"], "decision": "candidate",
                                  "pair_of": None, "wave": r["wave"], "issuer_class": r["issuer_class"]}
                                 for d, r in sorted(rows0.items())])
                cur.executemany(q("sample.chunk_insert_test"),
                                [{"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "issuer": r["issuer"],
                                  "year": r["year"], "chars": r["chars"], "score": r["score"], "subset_of": source,
                                  "wave": r["wave"]} for d in sorted(chosen) for r in by_doc_all[d]])
    by_wave = defaultdict(lambda: {"documents": 0, "chunks": 0})
    for d in chosen:
        by_wave[by_doc_all[d][0]["wave"]]["documents"] += 1
        by_wave[by_doc_all[d][0]["wave"]]["chunks"] += len(by_doc_all[d])
    return {"documents": len(chosen), "chunks": sum(len(by_doc_all[d]) for d in chosen),
            "new_documents": len(chosen - kept), "kept_documents": len(kept), "by_wave": dict(sorted(by_wave.items())),
            "cells": len({(by_doc_all[d][0]["year"], by_doc_all[d][0]["issuer"]) for d in chosen})}
