"""Sampling of a corpus wave (python -m agentee.cli --profile <p> sample --wave N [--rate r] [--dry-run]).

Work plan A16-A17, build step W5; project_description/sampling_criteria.md "Corpus waves". Earlier waves are frozen:
their sample rows are never changed, except the late files (an earlier wave's no_pdf whose file came with this wave),
which are decided again here.

  1 Population: the documents of the wave (car_manufacture.document_waves), with the same document rules as wave 1
    (sample.document_decision); a file docling failed on (a broken download) is decided docling_failed.
  2 Bilingual pairs: a new candidate that pairs (same issuer, day and subtype, other language) with a candidate of an
    earlier wave is dropped, whatever its language; then the pairs inside the wave, as in wave 1 (sample.mark_pairs).
  3 Scores, new chunks only: best bge-m3 cosine to sampling.cues, as in wave 1. Cached in
    results/waves/wave<N>/chunk_scores.json.gz, so a dry run and the real run embed once.
  4 Issuer class: core = an issuer of wave 1 or of sampling.core_issuers (LEI, else ISIN); every other issuer is tail.
  5 Budget = round(rate x candidate chunks of the wave); rate = --rate, else sampling.rate.
  6 Allocation over all candidate chunks: each core issuer x year cell first gets its best chunks up to the cell
    minimum, counting what earlier waves already picked in that cell; tail cells get no minimum; the rest of the
    budget goes to the best-scored chunks, core and tail alike. There is no filter on tail content at sampling
    (user, 2026-11-23): which tail primitives belong to the domain is decided after the run by pruning (A19).

A dry run writes nothing in the database: it writes the report (sample_report.json and sample_report.md) beside the
score cache. The real run refuses a wave whose documents are already ingested, and writes the wave's rows plus
allowed_changes.json (the late files' rows, for tests/wave_invariant.py check --allow-rows).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from agentee import db
from agentee.config import PIPELINE_DIR, Settings
from agentee.ingest import load_metadata
from agentee.queries import q
from agentee.sample import document_decision, mark_pairs

RESULTS = PIPELINE_DIR / "results" / "waves"


class SampleError(SystemExit):
    """The wave cannot be sampled as asked; nothing was written."""


# ------------------------------------------------------------------ allocation
def allocate_wave(chunks: list[dict], budget: int, min_per_cell: int, earlier: dict) -> tuple[int, int]:
    """Step 6, deterministic given the scores. `chunks`: c["core"], c["issuer"], c["year"], c["score"];
    `earlier` = {(issuer, year): chunks picked by earlier waves}. Sets c["picked_by"] ("cell_minimum" or "score").
    Returns (number of core cells, cell minimum used)."""
    cells = defaultdict(list)
    for c in chunks:
        if c["core"]:
            cells[(c["issuer"], c["year"])].append(c)
    per_cell = min(min_per_cell, max(1, budget // max(1, len(cells))))
    first = []
    for cell, v in cells.items():
        v.sort(key=lambda c: (-c["score"], c["chunk_id"]))
        first += v[:max(0, per_cell - earlier.get(cell, 0))]
    first = sorted(first, key=lambda c: (-c["score"], c["chunk_id"]))[:budget]
    for c in first:
        c["picked_by"] = "cell_minimum"
    rest = sorted((c for c in chunks if "picked_by" not in c), key=lambda c: (-c["score"], c["chunk_id"]))
    for c in rest[:max(0, budget - len(first))]:
        c["picked_by"] = "score"
    return len(cells), per_cell


# ------------------------------------------------------------------ scores
def _cache_key(s: Settings) -> str:
    return hashlib.sha256(json.dumps([s.embedding_model["model_id"], s.raw["sampling"]["cues"]],
                                     ensure_ascii=False).encode()).hexdigest()


def score_chunks(s: Settings, chunks: list[dict], cache: Path, embed=None) -> int:
    """Sets c["score"]; reuses the cache when the model and the cues are unchanged. Returns how many chunks were
    embedded now."""
    key = _cache_key(s)
    old = {}
    if cache.is_file():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("key") == key:
            old = data["chunks"]
    todo = [c for c in chunks if old.get(c["chunk_id"], [None])[0] != c["chars"]]
    for c in chunks:
        if old.get(c["chunk_id"], [None])[0] == c["chars"]:
            c["score"] = old[c["chunk_id"]][1]
    if todo:
        if embed is None:
            from agentee.resolve import embed as _embed
            embed = lambda texts: _embed(s, texts)                     # noqa: E731
        cues = embed(s.raw["sampling"]["cues"])
        for i in tqdm(range(0, len(todo), 64), desc="scoring chunks", unit="batch"):
            part = todo[i:i + 64]
            for c, a in zip(part, embed([c["text"] for c in part]) @ cues.T):
                c["score"] = float(np.max(a))
        old |= {c["chunk_id"]: [c["chars"], c["score"]] for c in chunks}
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, "wt", encoding="utf-8") as f:
            json.dump({"key": key, "chunks": old}, f)
    return len(todo)


# ------------------------------------------------------------------ run
def run(s: Settings, wave: int, rate: float | None = None, dry_run: bool = False, embed=None,
        out_dir: Path | None = None) -> dict:
    from agentee import waves

    cfg = s.raw["sampling"]
    keep, drop = set(s.raw["ingest"]["keep_labels"]), set(cfg["drop_subtypes"])
    rate = rate if rate is not None else cfg.get("rate")
    if not rate or not 0 < rate <= 1:
        raise SampleError("no sampling rate: give --rate or set sampling.rate (a number in (0, 1])")
    if wave < 2:
        raise SampleError("wave 1 is the original sample (sample without --wave)")
    out_dir = out_dir or RESULTS / f"wave{wave}"

    # ---- 1 population
    with waves.corpus_connect(s) as c:
        rows = c.execute(q("metadata.waves_doc_ids"), {"wave": wave}).fetchall()
    if not rows:
        raise SampleError(f"wave {wave} has no documents (wave load first)")
    late = {r["doc_id"] for r in rows if r["late_file"] is not None}
    pop = {r["doc_id"] for r in rows}
    metas_all = load_metadata(s)
    by_id = {}
    for m in metas_all:
        by_id.setdefault(m.doc_id, m)
    with db.connect(s) as conn:
        if conn.execute(q("sample.wave_ingested"), {"doc_ids": sorted(pop)}).fetchone()["n"]:
            raise SampleError(f"documents of wave {wave} are already ingested: the wave cannot be sampled again")
        earlier = {r["doc_id"]: r for r in conn.execute(q("sample.earlier_documents"), {"wave": wave})}
        wave1_issuers = {r["issuer"] for r in conn.execute(q("sample.wave1_issuers"))}
        cell_picks = {(r["issuer"], r["year"]): r["n"] for r in conn.execute(q("sample.earlier_cell_picks"),
                                                                                {"wave": wave})}
    clash = sorted(d for d in pop if d in earlier and d not in late)
    if clash:
        raise SampleError(f"{len(clash)} documents of wave {wave} are already in an earlier wave's sample "
                          f"(e.g. {clash[:3]}); only late files may be decided again")
    missing = sorted(d for d in pop if d not in by_id)
    if missing:
        raise SampleError(f"{len(missing)} documents of wave {wave} have no metadata row (e.g. {missing[:3]})")

    failed = {r["doc_id"] for r in rows if r["docling_failed"]}
    docs = []
    for d in tqdm(sorted(pop), desc="documents", unit="doc"):
        if d in failed:                                       # a file docling cannot read (broken download): no text
            m = by_id[d]
            docs.append({"doc_id": d, "issuer": m.lei or m.isin, "year": m.published_at.year,
                         "day": m.published_at.date(), "language": m.language, "info_type": m.info_type, "chars": 0,
                         "decision": "docling_failed", "pair_of": None})
        else:
            docs.append(document_decision(s, by_id[d], keep, drop))

    # ---- 2 pairs: with earlier waves first, then inside the wave
    earlier_cands = defaultdict(list)
    for d, r in earlier.items():
        if r["decision"] == "candidate" and d in by_id:
            m = by_id[d]
            earlier_cands[(r["issuer"], m.published_at.date(), r["info_type"])].append(r)
    cross = 0
    for d in docs:
        if d["decision"] != "candidate":
            continue
        mates = [r for r in earlier_cands.get((d["issuer"], d["day"], d["info_type"]), ())
                 if r["language"] != d["language"]]
        if mates:
            d["decision"], d["pair_of"] = "language_pair", sorted(r["doc_id"] for r in mates)[0]
            cross += 1
    mark_pairs(docs, cfg["prefer_language"])

    # ---- 4 issuer class
    core_set = wave1_issuers | set(cfg.get("core_issuers") or [])
    for d in docs:
        d["issuer_class"] = "core" if d["issuer"] in core_set else "tail"
        d["wave"] = wave

    # ---- 3 scores
    chunks = []
    for d in docs:
        if d["decision"] == "candidate":
            for ch in d["chunks"]:
                chunks.append({"chunk_id": ch["chunk_id"], "doc_id": d["doc_id"], "issuer": d["issuer"],
                               "year": d["year"], "chars": len(ch["text"]), "text": ch["text"],
                               "core": d["issuer_class"] == "core"})
    scored_now = score_chunks(s, chunks, out_dir / "chunk_scores.json.gz", embed)

    # ---- 5, 6 budget and allocation
    budget = min(round(rate * len(chunks)), len(chunks))
    core_cells, per_cell = allocate_wave(chunks, budget, cfg["min_per_cell"], cell_picks)

    issuer_names = defaultdict(Counter)
    for m in metas_all:
        if m.lei or m.isin:
            issuer_names[m.lei or m.isin][m.keyword_search] += 1
    report = _report(wave, rate, docs, chunks, budget, core_cells, per_cell, scored_now, cross, late, core_set,
                     wave1_issuers, issuer_names, dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    (out_dir / "sample_report.md").write_text(_report_md(report), encoding="utf-8")

    if not dry_run:
        with db.connect(s) as conn:
            with conn.transaction():
                conn.execute(q("sample.delete_wave_chunks"), {"wave": wave})
                with conn.cursor() as cur:
                    cur.executemany(q("sample.document_upsert_wave"),
                                    [{k: d[k] for k in ("doc_id", "issuer", "year", "language", "info_type", "chars",
                                                        "decision", "pair_of", "wave", "issuer_class")} for d in docs])
                    cur.executemany(q("sample.chunk_insert_wave"),
                                    [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "issuer": c["issuer"],
                                      "year": c["year"], "chars": c["chars"], "score": c["score"],
                                      "picked_by": c.get("picked_by"), "wave": wave} for c in chunks])
        (out_dir / "allowed_changes.json").write_text(json.dumps(
            {f"{s.schema}.sample_documents": sorted(late)}, indent=1), encoding="utf-8")
    return {k: report[k] for k in ("wave", "dry_run", "rate", "documents", "candidate_chunks", "budget",
                                   "picked_chunks", "picked_documents", "picked_by", "picked_by_class")} | {
        "report": str(out_dir / "sample_report.md")}


# ------------------------------------------------------------------ report
def _report(wave, rate, docs, chunks, budget, core_cells, per_cell, scored_now, cross, late, core_set,
            wave1_issuers, issuer_names, dry_run) -> dict:
    picked = [c for c in chunks if c.get("picked_by")]
    cls = lambda c: "core" if c["core"] else "tail"                   # noqa: E731
    by_issuer = {}
    for d in docs:
        k = d["issuer"]
        e = by_issuer.setdefault(k, {"issuer": k, "name": _name(issuer_names, k), "class": d["issuer_class"],
                                     "why": ("wave 1" if k in wave1_issuers else
                                             "sampling.core_issuers" if k in core_set else "tail"),
                                     "documents": 0, "candidate_documents": 0, "candidate_chunks": 0,
                                     "picked_chunks": 0, "picked_documents": set()})
        e["documents"] += 1
        e["candidate_documents"] += d["decision"] == "candidate"
    for c in chunks:
        e = by_issuer[c["issuer"]]
        e["candidate_chunks"] += 1
        if c.get("picked_by"):
            e["picked_chunks"] += 1
            e["picked_documents"].add(c["doc_id"])
    for e in by_issuer.values():
        e["picked_documents"] = len(e["picked_documents"])
    return {
        "wave": wave, "dry_run": dry_run, "rate": rate,
        "documents": dict(Counter(d["decision"] for d in docs)),
        "documents_by_class": dict(Counter(d["issuer_class"] for d in docs)),
        "late_files": sorted(late), "language_pairs_with_earlier_waves": cross,
        "candidate_chunks": len(chunks), "candidate_chunks_by_class": dict(Counter(cls(c) for c in chunks)),
        "scored_now": scored_now, "budget": budget, "core_cells": core_cells, "per_cell_minimum": per_cell,
        "picked_chunks": len(picked), "picked_documents": len({c["doc_id"] for c in picked}),
        "picked_by": dict(Counter(c["picked_by"] for c in picked)),
        "picked_by_class": dict(Counter(cls(c) for c in picked)),
        "issuers": sorted(by_issuer.values(), key=lambda e: (e["class"] != "core", -e["picked_chunks"],
                                                            -e["documents"])),
    }


def _name(issuer_names, key) -> str:
    names = issuer_names.get(key)
    return names.most_common(1)[0][0] if names else (key or "(no LEI or ISIN)")


def _report_md(r: dict) -> str:
    out = [f"# Wave {r['wave']} sampling report ({'dry run' if r['dry_run'] else 'written'})", "",
           f"- Rate {r['rate']}: budget {r['budget']} of {r['candidate_chunks']} candidate chunks "
           f"{r['candidate_chunks_by_class']}.",
           f"- Documents: {r['documents']}; by class {r['documents_by_class']}; late files {len(r['late_files'])}; "
           f"language pairs with earlier waves {r['language_pairs_with_earlier_waves']}.",
           f"- Core cells {r['core_cells']}, cell minimum {r['per_cell_minimum']}.",
           f"- Picked {r['picked_chunks']} chunks in {r['picked_documents']} documents; by {r['picked_by']}; by class "
           f"{r['picked_by_class']}.", "",
           "## Issuers", "",
           "| issuer | key | class | why | docs | cand. docs | cand. chunks | picked chunks | picked docs |",
           "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {e['name']} | {e['issuer']} | {e['class']} | {e['why']} | {e['documents']} | "
            f"{e['candidate_documents']} | {e['candidate_chunks']} | {e['picked_chunks']} | {e['picked_documents']} |"
            for e in r["issuers"]]
    return "\n".join(out) + "\n"
