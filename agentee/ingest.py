"""Stage 0, ingest (code only): metadata (CSV or the corpus database), docling items with labels (docling, or the
corpus's existing docling CSV), label filter, chunks, issuer registry."""
from __future__ import annotations

import csv
import hashlib
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

from agentee.config import PIPELINE_DIR, Settings
from agentee.queries import q
from agentee.text import norm_name, split_sentences

PARIS = ZoneInfo("Europe/Paris")
MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12}
DATE_RE = re.compile(r"(\d{1,2})(?:er)?\s+([a-zéûô]+)\s+(\d{4})(?:\s+à\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?", re.I)
DOCLING_CACHE = PIPELINE_DIR / ".cache" / "docling"


def parse_date(value: str) -> datetime:
    """'Publié le 29 octobre 2026 à 06:00:00' -> Europe/Paris datetime."""
    m = DATE_RE.search(value)
    if not m or m[2].lower() not in MONTHS:
        raise ValueError(f"unrecognised date {value!r}")
    return datetime(int(m[3]), MONTHS[m[2].lower()], int(m[1]), int(m[4] or 0), int(m[5] or 0), int(m[6] or 0),
                    tzinfo=PARIS)


@dataclass
class DocMeta:
    doc_id: str
    keyword_search: str
    published_at: datetime
    description: str
    isin: str | None
    lei: str | None
    language: str | None
    info_type: str | None
    url: str
    domain_id: str | None = None   # CSV column `domain`; None means the configured default_domain


def read_metadata(path: Path) -> list[DocMeta]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    out = []
    for r in rows:
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
        url = r["url"]
        out.append(DocMeta(
            doc_id=Path(url.split("?")[0]).stem, keyword_search=r.get("keyword_search", ""),
            published_at=parse_date(r["date"]), description=r.get("Description", ""),
            isin=r.get("ISIN") or None, lei=r.get("LEI") or None, language=r.get("Langue") or None,
            info_type=r.get("Type d’information") or r.get("Type d'information") or None, url=url,
            domain_id=r.get("domain") or None))
    return out


def load_metadata(s: Settings) -> list[DocMeta]:
    """Every document of the profile's corpus, from its CSV or from its database."""
    c = s.corpus
    if c.get("metadata_db"):
        return read_metadata_db(s, c["metadata_db"])
    return read_metadata(s.resolve(c["metadata_csv"]))


def read_metadata_db(s: Settings, dbname: str) -> list[DocMeta]:
    """Table info_financiere of the corpus database (read only). The LEI of a row without one is taken from another
    row of the same ISIN, else from gleif_equivalences, so that name variants of an issuer share one key."""
    import psycopg
    from psycopg.rows import dict_row

    from agentee import db

    with psycopg.connect(db.server_dsn(s, dbname), row_factory=dict_row) as c:
        rows = c.execute(q("metadata.info_financiere")).fetchall()
    return [DocMeta(doc_id=Path(r["file"]).stem, keyword_search=r["issuer"] or "", published_at=r["published_at"],
                    description=r["title"] or "", isin=r["isin"], lei=r["lei"], language=r["language"],
                    info_type=r["subtype"], url=r["url"] or "") for r in rows]


# ------------------------------------------------------------------ issuer registry
def seed_issuers(conn, metas: list[DocMeta]) -> int:
    """One Firm per distinct LEI (else ISIN), from the whole metadata. Its name is the most recent issuer name;
    every name variant (e.g. CARBONE LORRAINE / MERSEN) becomes an alias. Idempotent."""
    issuers: dict[str, list[DocMeta]] = {}
    for m in metas:
        key = m.lei or m.isin
        if key:
            issuers.setdefault(key, []).append(m)
    n = 0
    for key, ms in issuers.items():
        eid = f"iss:{key}"
        latest = max(ms, key=lambda m: m.published_at)
        name = latest.keyword_search or key
        cur = conn.execute(q("issuers.entity_insert"),
                           {"entity_id": eid, "name": name, "lei": latest.lei, "isin": latest.isin})
        n += cur.rowcount
        for alias in sorted({m.keyword_search for m in ms if m.keyword_search} | {name}):
            conn.execute(q("aliases.insert"),
                         {"entity_id": eid, "alias": alias, "norm": norm_name(alias, "org"), "source": "metadata"})
    return n


def issuer_id(meta_row: dict) -> str | None:
    key = meta_row.get("lei") or meta_row.get("isin")
    return f"iss:{key}" if key else None


# ------------------------------------------------------------------ docling
_CONVERTER = None


def _converter():
    global _CONVERTER
    if _CONVERTER is None:
        from docling.document_converter import DocumentConverter
        _CONVERTER = DocumentConverter()
    return _CONVERTER


def docling_items(pdf: Path) -> tuple[list[dict], int, str]:
    """All docling items in reading order: label, page, level, text. Cached by file hash and docling version."""
    from docling_core.types.doc import DoclingDocument

    data = pdf.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    cache = DOCLING_CACHE / f"{sha}-{version('docling')}.json"
    if cache.exists():
        doc = DoclingDocument.load_from_json(cache)
    else:
        doc = _converter().convert(pdf).document
        DOCLING_CACHE.mkdir(parents=True, exist_ok=True)
        doc.save_as_json(cache)
    items = []
    for item, level in doc.iterate_items():
        label = getattr(getattr(item, "label", None), "value", None)
        if label is None:
            continue
        text = getattr(item, "text", "") or ""
        if label == "table":
            try:
                text = item.export_to_markdown(doc=doc)
            except Exception:
                text = ""
        prov = getattr(item, "prov", None) or []
        items.append({"label": label, "page": prov[0].page_no if prov else None, "level": level,
                      "text": clean(text)})
    return items, len(doc.pages), sha


def docling_csv_items(pdf: Path, with_sha: bool = True) -> tuple[list[dict], int, str | None]:
    """Items from the corpus's existing docling output <doc_id>_extracted.csv (columns index_in_doc; label; text;
    page_num). It has no heading level: every header is level 1. Page count = highest page with an item."""
    csv.field_size_limit(sys.maxsize)
    path = pdf.with_name(pdf.stem + "_extracted.csv")
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        rows = sorted(csv.DictReader(fh, delimiter=";"), key=lambda r: int(r["index_in_doc"] or 0))
    items = [{"label": r["label"], "page": int(r["page_num"]) if (r["page_num"] or "").isdigit() else None,
              "level": 1, "text": clean(r["text"] or "")} for r in rows]
    pages = max((it["page"] for it in items if it["page"]), default=0)
    return items, pages, hashlib.sha256(pdf.read_bytes()).hexdigest() if with_sha else None


def document_items(s: Settings, pdf: Path, with_sha: bool = True) -> tuple[list[dict], int, str | None]:
    return docling_csv_items(pdf, with_sha) if s.corpus.get("docling_csv") else docling_items(pdf)


def clean(text: str) -> str:
    return re.sub(r"[ \t ]+", " ", text).strip()


def make_chunks(doc_id: str, items: list[dict], keep: set[str], target: int, overlap_max: int) -> list[dict]:
    """Group kept items into chunks of about `target` characters. A section header always starts a new
    chunk once the current one is half full. The last paragraph is repeated at the start of the next chunk
    when it is short (overlap)."""
    chunks: list[dict] = []
    section: dict[int, str] = {}
    cur: list[tuple[int, dict]] = []

    def path() -> str:
        return " > ".join(section[k] for k in sorted(section))

    def emit():
        if not cur:
            return
        body = "\n\n".join(("## " + it["text"]) if it["label"] in ("title", "section_header") else it["text"]
                           for _, it in cur)
        pages = [it["page"] for _, it in cur if it["page"] is not None]
        chunks.append({"chunk_id": f"{doc_id}:{len(chunks):04d}", "seq": len(chunks), "text": body,
                       "page_start": min(pages) if pages else None, "page_end": max(pages) if pages else None,
                       "section_path": cur_path[0], "item_first": cur[0][0], "item_last": cur[-1][0]})

    cur_path = [""]
    size = 0
    starting = True
    for i, it in enumerate(items):
        if it["label"] not in keep or not it["text"]:
            continue
        is_header = it["label"] in ("title", "section_header")
        n = len(it["text"]) + 2
        if cur and (size + n > target or (is_header and size > target // 2)):
            last = cur[-1]
            emit()
            carry = (not is_header and last[1]["label"] not in ("title", "section_header")
                     and len(last[1]["text"]) <= overlap_max)
            cur = [last] if carry else []
            size = len(last[1]["text"]) + 2 if carry else 0
            starting = True
        if is_header:
            lvl = it["level"] or 1
            for k in [k for k in section if k >= lvl]:
                del section[k]
            section[lvl] = it["text"][:120]
        if starting:
            cur_path[0] = path()
            starting = False
        cur.append((i, it))
        size += n
    emit()
    return chunks


def ingest_document(conn, s: Settings, meta: DocMeta) -> dict:
    pdf = s.documents_dir / f"{meta.doc_id}.pdf"
    if not pdf.exists():
        raise FileNotFoundError(pdf)
    items, pages, sha = document_items(s, pdf)
    ic = s.raw["ingest"]
    keep = set(ic["keep_labels"])
    chunks = make_chunks(meta.doc_id, items, keep, ic["chunk_target_chars"], ic["overlap_max_chars"])
    conn.execute(q("documents.upsert_ingested"), {
        "doc_id": meta.doc_id, "keyword_search": meta.keyword_search, "published_at": meta.published_at,
        "year": meta.published_at.year, "description": meta.description, "isin": meta.isin, "lei": meta.lei,
        "language": meta.language, "info_type": meta.info_type, "url": meta.url, "file_sha256": sha,
        "page_count": pages, "domain_id": s.domain_of(meta.domain_id)})
    conn.execute(q("chunks.delete_document"), {"doc_id": meta.doc_id})
    conn.execute(q("doc_items.delete_document"), {"doc_id": meta.doc_id})
    with conn.cursor() as cur:
        cur.executemany(q("doc_items.insert"),
                        [{"doc_id": meta.doc_id, "ordinal": i, "label": it["label"], "page": it["page"],
                          "level": it["level"], "text": it["text"], "kept": it["label"] in keep}
                         for i, it in enumerate(items)])
        sampled = sampled_chunks(conn, meta.doc_id)
        cur.executemany(q("chunks.insert"),
                        [{"chunk_id": c["chunk_id"], "doc_id": meta.doc_id, "seq": c["seq"],
                          "page_start": c["page_start"], "page_end": c["page_end"], "section_path": c["section_path"],
                          "item_first": c["item_first"], "item_last": c["item_last"], "text": c["text"],
                          "selected": sampled is None or c["chunk_id"] in sampled}
                         for c in chunks])
        sentences = [{"chunk_id": c["chunk_id"], "sid": k, "char_start": a, "char_end": b, "text": c["text"][a:b]}
                     for c in chunks for k, (a, b) in enumerate(split_sentences(c["text"]), 1)]
        cur.executemany(q("sentences.insert"), sentences)
    kept = sum(1 for it in items if it["label"] in keep and it["text"])
    return {"doc_id": meta.doc_id, "pages": pages, "items": len(items), "kept_items": kept, "chunks": len(chunks),
            "sentences": len(sentences), "selected": len(chunks) if sampled is None else sum(c["chunk_id"] in sampled for c in chunks)}


def chunk_sentences(conn, chunk_id: str) -> list[dict]:
    """The numbered sentences of a chunk, as ingest stored them: [{sid, char_start, char_end, text}]."""
    return conn.execute(q("sentences.of_chunk"), {"chunk_id": chunk_id}).fetchall()


def sampled_chunks(conn, doc_id: str) -> set[str] | None:
    """Chunk ids picked by the profile's sample; None when the profile has no sample (every chunk is processed)."""
    if not conn.execute(q("sample.any_chunk")).fetchone():
        return None
    return {r["chunk_id"] for r in conn.execute(q("sample.picked_chunks_of_document"), {"doc_id": doc_id})}
