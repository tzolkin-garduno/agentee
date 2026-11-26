"""Corpus waves, step W1 (work plan §8): does the installed docling reproduce the corpus's existing
<doc_id>_extracted.csv files?

Takes 20 wave-1 PDFs (fixed seed, spread over sampling decisions, subtypes and sizes), runs docling on each under
several settings, writes the items in the existing CSV format to results/waves/w1/<setting>/ (never next to the PDFs),
and compares with the existing file: items, labels, kept text, the document rules (empty, garbled) and the chunks the
ingest chunker makes from them (chunk ids are <doc_id>:<seq>, so equal ids need equal chunk counts; the texts are
compared too). Report: results/waves/w1/spike_w1.json; summary printed.
  ../.venv/bin/python tests/spike_w1_docling.py [--settings default,no_ocr] [--n 20]
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import psycopg

from agentee import db
from agentee.config import load_settings
from agentee.ingest import clean, docling_csv_items, make_chunks

OUT = Path(__file__).resolve().parents[1] / "results/waves/w1"


def converter(setting: str):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    if setting == "no_ocr":
        opts.do_ocr = False
    elif setting == "no_ocr_no_tables":
        opts.do_ocr = False
        opts.do_table_structure = False
    elif setting != "default":
        raise SystemExit(f"unknown setting {setting}")
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def new_items(conv, pdf: Path) -> tuple[list[dict], int]:
    doc = conv.convert(pdf).document
    items = []
    for item, level in doc.iterate_items():
        label = getattr(getattr(item, "label", None), "value", None)
        if label is None:
            continue
        prov = getattr(item, "prov", None) or []
        items.append({"label": label, "page": prov[0].page_no if prov else None, "level": level,
                      "text": clean(getattr(item, "text", "") or "")})
    return items, len(doc.pages)


def write_csv(path: Path, items: list[dict], pdf_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["index_in_doc", "label", "text", "page_num", "fichierdecontenu_inf_fic_nom"])
        for i, it in enumerate(items):
            w.writerow([i, it["label"], it["text"], it["page"] or "", pdf_name])


def rules(items, keep, min_space):
    text = "".join(it["text"] for it in items if it["label"] in keep)
    if not text.strip():
        return "empty_text", text
    return ("garbled_text" if text.count(" ") / len(text) < min_space else "candidate"), text


def pick(s, n: int) -> list[dict]:
    """Fixed seed: 12 candidates over subtypes and size, 3 language pairs, 3 garbled, 2 empty."""
    with psycopg.connect(db.server_dsn(s)) as c:
        rows = c.execute("select doc_id, decision, info_type, chars from qwen_full.sample_documents "
                         "where decision in ('candidate','language_pair','garbled_text','empty_text')").fetchall()
    rnd = random.Random(20261122)
    by = {}
    for d, dec, t, ch in rows:
        pages = _old_pages(s.documents_dir / f"{d}.pdf")
        if pages and pages <= 60:            # keep the spike short; long reports are timed separately
            by.setdefault(dec, []).append({"doc_id": d, "decision": dec, "info_type": t, "chars": ch, "pages": pages})
    out = []
    cands = sorted(by["candidate"], key=lambda r: r["chars"])
    third = len(cands) // 3
    for part in (cands[:third], cands[third:2 * third], cands[2 * third:]):
        types = {}
        for r in part:
            types.setdefault(r["info_type"], []).append(r)
        chosen = []
        for t in sorted(types):
            chosen.append(rnd.choice(types[t]))
        rnd.shuffle(chosen)
        out += chosen[:4]
    for dec, k in (("language_pair", 3), ("garbled_text", 3), ("empty_text", 2)):
        out += rnd.sample(by[dec], min(k, len(by[dec])))
    return out[:n]


def _old_pages(pdf: Path) -> int | None:
    if not pdf.with_name(pdf.stem + "_extracted.csv").exists():
        return None
    return docling_csv_items(pdf, with_sha=False)[1]


def compare(doc_id, old, new, keep, ic, min_space) -> dict:
    lab_old, lab_new = Counter(i["label"] for i in old), Counter(i["label"] for i in new)
    r_old, t_old = rules(old, keep, min_space)
    r_new, t_new = rules(new, keep, min_space)
    c_old = make_chunks(doc_id, old, keep, ic["chunk_target_chars"], ic["overlap_max_chars"])
    c_new = make_chunks(doc_id, new, keep, ic["chunk_target_chars"], ic["overlap_max_chars"])
    same_chunks = sum(a["text"] == b["text"] for a, b in zip(c_old, c_new))
    seq_old = [(i["label"], i["text"]) for i in old if i["text"]]
    seq_new = [(i["label"], i["text"]) for i in new if i["text"]]
    txt_old = [t for _, t in seq_old]
    txt_new = [t for _, t in seq_new]
    return {
        "items_old": len(old), "items_new": len(new),
        "labels_old": dict(lab_old), "labels_new": dict(lab_new),
        "item_texts_identical_share": round(difflib.SequenceMatcher(None, txt_old, txt_new, autojunk=False).ratio(), 3),
        "items_identical_with_label": seq_old == seq_new,
        "kept_chars_old": len(t_old), "kept_chars_new": len(t_new),
        "kept_text_similarity": round(difflib.SequenceMatcher(None, t_old, t_new, autojunk=False).ratio(), 3)
        if len(t_old) + len(t_new) < 400_000 else None,
        "space_ratio_old": round(t_old.count(" ") / len(t_old), 3) if t_old else None,
        "space_ratio_new": round(t_new.count(" ") / len(t_new), 3) if t_new else None,
        "rule_old": r_old, "rule_new": r_new,
        "chunks_old": len(c_old), "chunks_new": len(c_new), "chunks_same_text": same_chunks,
        "chunk_ids_identical": len(c_old) == len(c_new),
        "first_item_diff": next(([a, b] for a, b in zip(seq_old, seq_new) if a != b), None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="default,no_ocr")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    s = load_settings("qwen_full")
    keep = set(s.raw["ingest"]["keep_labels"])
    ic, min_space = s.raw["ingest"], s.raw["sampling"]["min_space_ratio"]
    docs = pick(s, a.n)
    report = {"docling": version("docling"), "docling_core": version("docling-core"),
              "docling_ibm_models": version("docling-ibm-models"), "documents": docs, "settings": {}}
    for setting in a.settings.split(","):
        conv = converter(setting)
        res = {}
        for d in docs:
            pdf = s.documents_dir / f"{d['doc_id']}.pdf"
            old, _, _ = docling_csv_items(pdf, with_sha=False)
            t0 = time.time()
            try:
                new, pages = new_items(conv, pdf)
            except Exception as e:                       # noqa: BLE001  (spike: record and go on)
                res[d["doc_id"]] = {"error": repr(e)[:300]}
                continue
            dt = time.time() - t0
            write_csv(OUT / setting / f"{d['doc_id']}_extracted.csv", new, pdf.name)
            r = compare(d["doc_id"], old, new, keep, ic, min_space)
            r.update(seconds=round(dt, 1), pages=pages)
            res[d["doc_id"]] = r
            print(f"{setting:8} {d['doc_id']:26} {d['decision']:13} p{pages:3} {dt:6.1f}s items {r['items_old']:4}->"
                  f"{r['items_new']:4} text~{r['item_texts_identical_share']:.2f} rule {r['rule_old']}->{r['rule_new']} "
                  f"chunks {r['chunks_old']}->{r['chunks_new']} same {r['chunks_same_text']}", flush=True)
        report["settings"][setting] = res
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "spike_w1.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("written", OUT / "spike_w1.json")


if __name__ == "__main__":
    sys.exit(main())
