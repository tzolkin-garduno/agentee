"""Corpus waves (work plan A14-A19; project_description/sampling_criteria.md, "Corpus waves").

New documents arrive in waves; each wave is added without redoing the earlier ones. The table document_waves, in the
corpus database beside info_financiere, records the wave of every metadata row. This module creates it and records
wave 1 (the rows present when it is created), and loads a new wave (metadata, files, late files); docling and the wave
sampling come in later build steps (W4-W5). agentee writes to the corpus database only here (D11 said read only;
amended by A14).
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
import sys
import uuid
import zlib
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from agentee import db
from agentee.config import Settings
from agentee.queries import q, statements


def corpus_connect(s: Settings, autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(db.server_dsn(s, s.corpus["metadata_db"]), autocommit=autocommit, row_factory=dict_row)


def ensure_table(s: Settings) -> None:
    """Create document_waves if it does not exist (idempotent)."""
    with corpus_connect(s, autocommit=True) as c:
        for st in statements("ddl.document_waves"):
            c.execute(st)


def file_row(pdf_dir: Path, recordid: str, file: str | None, wave: int, metadata_file: str | None,
             also_in: Path | None = None) -> dict:
    """One document_waves row: the file named by the metadata (fichierdecontenu_inf_fic_nom, its last path part),
    whether it is there when the wave is loaded (in the corpus directory, or in `also_in`, the originals about to be
    moved there), and whether its docling output already exists. Wave 1 (the rows present before waves): a PDF
    without an existing _extracted.csv was not there when wave 1 was sampled (all of wave 1's PDFs were extracted
    before agentee), so it counts as missing: it is a late file and joins the next wave (A16)."""
    name = Path(file).name if file else None
    stem = Path(name).stem if name else recordid
    has_file = bool(name) and ((pdf_dir / name).is_file() or bool(also_in and (also_in / name).is_file()))
    existing = has_file and (pdf_dir / f"{stem}_extracted.csv").is_file()
    if wave == 1 and metadata_file is None and has_file and not existing and name.lower().endswith(".pdf"):
        has_file = False
    return {"recordid": recordid, "doc_id": stem, "file_name": name, "wave": wave, "metadata_file": metadata_file,
            "has_file": has_file, "docling": "existing_csv" if existing else None}


def backfill_wave1(s: Settings) -> dict:
    """Record every metadata row as wave 1, once: only while document_waves is empty. Afterwards new rows are given
    their wave when they are loaded (wave add), so rows inserted by hand later are never taken for wave 1."""
    ensure_table(s)
    with corpus_connect(s) as c:
        n = c.execute(q("metadata.waves_count")).fetchone()["n"]
        if n:
            return {"recorded": 0, "already": n}
        rows = [file_row(s.documents_dir, r["recordid"], r["file"], 1, None)
                for r in c.execute(q("metadata.waves_unrecorded")).fetchall()]
        with c.cursor() as cur:
            cur.executemany(q("metadata.waves_insert"), rows)
        c.commit()
    return {"recorded": len(rows), "with_file": sum(r["has_file"] for r in rows),
            "existing_csv": sum(r["docling"] == "existing_csv" for r in rows)}


def summary(s: Settings) -> list[dict]:
    with corpus_connect(s) as c:
        return [dict(r) for r in c.execute(q("metadata.waves_summary")).fetchall()]


# ------------------------------------------------------------------ docling of a wave (wave docling; wave add, part 2)
CSV_COLUMNS = ["index_in_doc", "label", "text", "page_num", "fichierdecontenu_inf_fic_nom"]


def docling_settings(s: Settings) -> dict:
    d = s.corpus.get("docling") or {}
    return {"version": d.get("version"), "ocr": d.get("ocr", True), "table_structure": d.get("table_structure", True)}


def make_converter(settings: dict):
    """docling's PDF converter with the configured settings; refuses another installed docling version (A15)."""
    from importlib.metadata import version

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    have = version("docling")
    if have != settings["version"]:
        raise WaveError(f"docling {have} is installed, the configuration asks for {settings['version']} "
                        "(corpora.<corpus>.docling.version)")
    opts = PdfPipelineOptions()
    opts.do_ocr = settings["ocr"]
    opts.do_table_structure = settings["table_structure"]
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def docling_rows(doc) -> list[list]:
    """All items of a docling document in reading order, as rows of the corpus's _extracted.csv format
    (index_in_doc; label; text; page_num; file). Tables and pictures have no text, as in the existing files."""
    rows = []
    for item, _level in doc.iterate_items():
        label = getattr(getattr(item, "label", None), "value", None)
        if label is None:
            continue
        prov = getattr(item, "prov", None) or []
        text = "" if label in ("table", "picture") else (getattr(item, "text", "") or "")
        rows.append([len(rows), label, text, prov[0].page_no if prov else ""])
    return rows


def write_extracted_csv(path: Path, rows: list[list], pdf_name: str) -> None:
    """Written to a temporary name, then renamed: a stopped run never leaves half a file."""
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow(r + [pdf_name])
    tmp.replace(path)


def shard_of(recordid: str, n: int) -> int:
    """Fixed share of a document among n workers (stable across runs; docling_run's `shard`)."""
    return zlib.crc32(recordid.encode()) % n


def pdf_pages(path: Path) -> int:
    """Page count of a PDF (1 when it cannot be read: such a PDF fails quickly in docling anyway)."""
    import pypdfium2

    try:
        doc = pypdfium2.PdfDocument(str(path))
        try:
            return max(len(doc), 1)
        finally:
            doc.close()
    except Exception:                                       # noqa: BLE001
        return 1


def split_even(items: list, weights: list[int], n: int) -> list[list]:
    """items over n lists of about equal total weight (largest first, each to the lightest list); each list keeps the
    items' original order. Lists may be empty when there are fewer items than n."""
    loads, parts = [0] * n, [[] for _ in range(n)]
    for i in sorted(range(len(items)), key=lambda i: (-weights[i], i)):
        k = min(range(n), key=lambda k: (loads[k], k))
        loads[k] += weights[i]
        parts[k].append(i)
    return [[items[i] for i in sorted(p)] for p in parts]


def docling_parallel(s: Settings, workers: int, wave: int | None = None, limit: int | None = None,
                     retry_failed: bool = False, progress=print) -> dict:
    """docling_run in `workers` processes, each with its own converter. The parent takes the wave's to-do list once
    and splits it over the workers by page count (split_even), so every worker has work even on a resumed run; no
    document is given to two workers. Resumable like docling_run. docling's output for a PDF does not depend on the
    other processes, so the files are the same as with one process. --limit is per worker."""
    import multiprocessing as mp
    import queue as queuemod

    from psycopg.types.json import Jsonb

    todo, wave, skipped = _docling_todo(s, wave, retry_failed)
    parts = split_even([r["recordid"] for r in todo], [pdf_pages(s.documents_dir / r["file_name"]) for r in todo],
                       workers)
    if limit is not None:
        parts = [p[:limit] for p in parts]
    active = [k for k in range(workers) if parts[k]]
    progress(f"{len(todo)} PDFs to do over {len(active)} workers: " + ", ".join(f"w{k} {len(parts[k])}" for k in active))
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    given_up: set[str] = set()                              # recorded as failed by the parent, or settled by a worker
    ocr_off: set[str] = set()
    ocr_configured = docling_settings(s)["ocr"]

    def start(k: int):
        ids = [x for x in parts[k] if x not in given_up]
        p = ctx.Process(target=_worker, args=(str(s.path), s.profile, wave, retry_failed, k, ids, sorted(ocr_off), out))
        p.start()
        return p

    # A worker can die without a word (a SIGSEGV in OpenCV's resize under RapidOCR, W4): the parent then restarts it
    # on what is left of its list. The PDF it was on is tried again; one that kills a worker CRASH_LIMIT times with
    # OCR on is given to the worker again with OCR off (the OCR fallback), and CRASH_LIMIT times with OCR off it is
    # recorded as failed and left out, so a run always ends. One worker runs the same way (a crash stops nothing).
    procs = {k: start(k) for k in active}
    current: dict[int, dict] = {}
    crashes: dict[str, int] = {}
    reports: dict[int, list[dict]] = {k: [] for k in active}
    finished: set[int] = set()
    while len(finished) < len(active):
        try:
            msg = out.get(timeout=5)
        except queuemod.Empty:
            for k, p in list(procs.items()):
                if k in finished or p.is_alive():
                    continue
                p.join()
                try:                                        # a message sent just before the exit may still be queued
                    while True:
                        _handle(out.get_nowait(), current, reports, finished, given_up)
                except queuemod.Empty:
                    pass
                if k in finished:
                    continue
                r = current.pop(k, None)
                text = f"w{k} CRASHED (exit code {p.exitcode})"
                if r:
                    key = (r["recordid"], r["mode"])
                    crashes[key] = n = crashes.get(key, 0) + 1
                    text += f" on {r['doc_id']}, OCR {r['mode']} ({n}/{CRASH_LIMIT})"
                    if n >= CRASH_LIMIT and r["mode"] == "on" and ocr_configured:
                        ocr_off.add(r["recordid"])
                        text += ": next try with OCR off"
                    elif n >= CRASH_LIMIT:
                        settings = docling_settings(s)
                        used = settings if not ocr_configured else {**settings, "ocr": False,
                                                                      "ocr_fallback": "worker crashed with OCR on"}
                        with corpus_connect(s, autocommit=True) as c:
                            c.execute(q("metadata.waves_docling_set"), {
                                "recordid": r["recordid"], "docling": "failed", "docling_version": settings["version"],
                                "docling_settings": Jsonb(used),
                                "docling_error": (f"worker crashed {CRASH_LIMIT} times with OCR on and {n} times with "
                                                  f"OCR off (exit code {p.exitcode})" if ocr_configured else
                                                  f"worker crashed {n} times (exit code {p.exitcode})")})
                        given_up.add(r["recordid"])
                        reports[k].append({"done": 0, "failed": 1, "ocr_off": 0, "pages": 0, "seconds": 0.0})
                        text += ": recorded as failed"
                progress(text + "; restarting the worker")
                procs[k] = start(k)
            continue
        _handle(msg, current, reports, finished, given_up)
    for p in procs.values():
        p.join()
    total = {"wave": wave, "workers": len(active), "to_do": len(todo), "skipped": skipped,
             "restarts": sum(crashes.values())}
    for key in ("done", "failed", "ocr_off", "pages"):
        total[key] = sum(r[key] for rs in reports.values() for r in rs)
    total["seconds"] = max((r["seconds"] for rs in reports.values() for r in rs), default=0.0)
    total["per_worker"] = [{"worker": k, "given": len(parts[k]), "done": sum(r["done"] for r in rs),
                            "failed": sum(r["failed"] for r in rs), "ocr_off": sum(r.get("ocr_off", 0) for r in rs),
                            "pages": sum(r["pages"] for r in rs),
                            "starts": sum(1 for r in rs if "to_do" in r)} for k, rs in sorted(reports.items())]
    return total


CRASH_LIMIT = 2


def _handle(msg, current: dict, reports: dict, finished: set, settled: set) -> None:
    kind, k, payload = msg
    if kind == "start":
        current[k] = payload
    elif kind == "settled":                                 # done or failed: a restarted worker does not take it again
        current.pop(k, None)
        settled.add(payload)
    elif kind == "report":
        current.pop(k, None)
        reports[k].append(payload)
        finished.add(k)


def _worker(cfg: str, profile: str, wave: int, retry_failed: bool, k: int, ids: list[str], ocr_off: list[str],
            out) -> None:
    from agentee.config import load_settings
    s = load_settings(profile, Path(cfg))
    try:
        r = docling_run(s, wave, None, retry_failed, only=ids, ocr_off=ocr_off,
                        progress=lambda m: print(f"w{k} {m}", flush=True),
                        on_start=lambda row, mode: out.put(("start", k, {"recordid": row["recordid"],
                                                                          "doc_id": row["doc_id"], "mode": mode})),
                        on_settled=lambda row: out.put(("settled", k, row["recordid"])))
    except BaseException as exc:                              # noqa: BLE001  (report, never hang the parent)
        r = {"to_do": 0, "done": 0, "failed": 0, "ocr_off": 0, "pages": 0, "seconds": 0.0, "error": repr(exc)}
        print(f"w{k} STOPPED {exc!r}", flush=True)
    out.put(("report", k, r))


def _docling_todo(s: Settings, wave: int | None, retry_failed: bool) -> tuple[list[dict], int, dict]:
    """The wave's PDFs still without docling output (oldest first), the wave number and the skipped counts."""
    ensure_table(s)
    drop = list(s.raw["sampling"]["drop_subtypes"])
    with corpus_connect(s) as c:
        if wave is None:
            wave = c.execute(q("metadata.waves_max")).fetchone()["wave"]
        todo = c.execute(q("metadata.waves_docling_todo"),
                         {"wave": wave, "retry_failed": retry_failed, "drop_subtypes": drop}).fetchall()
        skipped = dict(c.execute(q("metadata.waves_docling_skipped"), {"wave": wave, "drop_subtypes": drop}).fetchone())
    return todo, wave, skipped


def docling_run(s: Settings, wave: int | None = None, limit: int | None = None, retry_failed: bool = False,
                converter=None, progress=print, shard: tuple[int, int] | None = None, on_start=None,
                only: list[str] | None = None, ocr_off=None, converter_no_ocr=None, on_settled=None) -> dict:
    """docling on the PDFs of a wave that have no _extracted.csv yet (oldest first), skipping dropped subtypes, rows
    without a file and files that are not PDFs. Resumable: each document is recorded as soon as its file is written,
    so running it again continues where it stopped. A PDF docling cannot read is recorded as failed with its error
    (taken again only with retry_failed). Existing _extracted.csv files are never touched: a row that had one when
    its wave was loaded is 'existing_csv' and never taken. `shard` (k, n) or `only` (record ids) restrict the run to
    part of the wave. OCR fallback (user, 2026-11-22): with OCR configured on, a PDF docling fails on is converted
    again with OCR off, and is recorded as failed only when that fails too; `ocr_off` (record ids) go straight to
    OCR off. A document done with OCR off has `"ocr": false` and `ocr_fallback` (the reason) in docling_settings."""
    import time

    from psycopg.types.json import Jsonb

    settings = docling_settings(s)
    pdf_dir = s.documents_dir
    todo, wave, skipped = _docling_todo(s, wave, retry_failed)
    to_do_all = len(todo)
    if shard:
        todo = [r for r in todo if shard_of(r["recordid"], shard[1]) == shard[0]]
    if only is not None:
        keep = set(only)
        todo = [r for r in todo if r["recordid"] in keep]
    report = {"wave": wave, "to_do": len(todo), "skipped": skipped, "done": 0, "failed": 0, "ocr_off": 0, "pages": 0,
              "seconds": 0.0, "to_do_all": to_do_all, "shard": shard[0] if shard else None}
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return report
    convs = {"on": converter}
    t_all = time.time()

    def convert(mode: str, pdf: Path):
        if convs.get(mode) is None:
            given = (converter_no_ocr or converter) if mode == "off" else None     # tests pass fakes
            convs[mode] = given or make_converter(settings if mode == "on" else {**settings, "ocr": False})
        return convs[mode].convert(pdf).document

    forced_off = set(ocr_off or ())
    with corpus_connect(s, autocommit=True) as c:
        for i, r in enumerate(todo, 1):
            pdf = pdf_dir / r["file_name"]
            t0 = time.time()
            # OCR on (the configured settings) first; if docling fails, again with OCR off; a PDF whose OCR crashed
            # the worker (parent's ocr_off) goes straight to OCR off. Settings recorded are the ones that worked.
            if not settings["ocr"]:
                modes = ["on"]
            elif r["recordid"] in forced_off:
                modes = ["off"]
            else:
                modes = ["on", "off"]
            errors, done = [], False
            for mode in modes:
                used = settings if mode == "on" else {**settings, "ocr": False, "ocr_fallback": (
                    "worker crashed with OCR on" if r["recordid"] in forced_off else f"OCR on failed: {errors[-1]}"[:300])}
                if on_start:
                    on_start(r, mode)
                try:
                    doc = convert(mode, pdf)
                    rows = docling_rows(doc)
                    # a CSV here for a row without docling output can only be ours (a stop between the rename and
                    # the update below): rows that had one when loaded are existing_csv and never selected
                    write_extracted_csv(pdf_dir / f"{r['doc_id']}_extracted.csv", rows, r["file_name"])
                    c.execute(q("metadata.waves_docling_set"), {
                        "recordid": r["recordid"], "docling": "docling", "docling_version": settings["version"],
                        "docling_settings": Jsonb(used), "docling_error": None})
                    report["done"] += 1
                    report["pages"] += len(doc.pages)
                    report["ocr_off"] += mode == "off"
                    status = f"{len(doc.pages)} p, {len(rows)} items" + (" (OCR off)" if mode == "off" else "")
                    done = True
                    break
                except Exception as exc:                   # noqa: BLE001  (one bad PDF must not stop the wave)
                    errors.append(f"{type(exc).__name__}: {exc}")
                    failed_with = used
            if not done:
                labels = ["OCR on", "OCR off"] if modes == ["on", "off"] else [f"OCR {'off' if modes == ['off'] else 'on'}"]
                c.execute(q("metadata.waves_docling_set"), {
                    "recordid": r["recordid"], "docling": "failed", "docling_version": settings["version"],
                    "docling_settings": Jsonb(failed_with),
                    "docling_error": "; ".join(f"{m}: {e}" for m, e in zip(labels, errors))[:1000]})
                report["failed"] += 1
                status = "FAILED " + " / ".join(e.split(":")[0] for e in errors)
            if on_settled:
                on_settled(r)
            dt = time.time() - t0
            progress(f"[{i}/{len(todo)}] {r['doc_id']} {status} {dt:.1f} s")
    report["seconds"] = round(time.time() - t_all, 1)
    return report


# ------------------------------------------------------------------ loading a wave (wave load; wave add, part 1)
class WaveError(SystemExit):
    """A problem found before anything is written or moved."""


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv_rows(path: Path, columns: list[str]) -> list[tuple]:
    """A metadata CSV: separator ';' or ',' (the one its header line holds more of); its columns must be exactly
    info_financiere's (any order); an empty cell or the text NULL is SQL NULL. Rows come out in table column order."""
    csv.field_size_limit(sys.maxsize)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        header = fh.readline()
        sep = ";" if header.count(";") >= header.count(",") else ","
        fh.seek(0)
        reader = csv.reader(fh, delimiter=sep)
        names = [n.strip() for n in next(reader)]
        if sorted(names) != sorted(columns) or len(set(names)) != len(names):
            missing, extra = sorted(set(columns) - set(names)), sorted(set(names) - set(columns))
            raise WaveError(f"{path.name}: columns differ from info_financiere (missing {missing}, unknown {extra})")
        pos = [names.index(c) for c in columns]
        rows = []
        for n, r in enumerate(reader, start=2):
            if not r:
                continue
            if len(r) != len(names):
                raise WaveError(f"{path.name}: record {n} has {len(r)} fields, the header {len(names)}")
            rows.append(tuple(None if r[i] in ("", "NULL") else r[i] for i in pos))
    return rows


def read_dump_rows(s: Settings, path: Path, columns: list[str]) -> list[tuple]:
    """A pg_dump (custom or tar format) holding info_financiere: restored into a throwaway database, read, dropped.
    Never restored onto the corpus database itself."""
    tmp = f"zz_wave_restore_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(db.server_dsn(s, "postgres"), autocommit=True) as c:
        c.execute(q("server.create_database", database=tmp))
    try:
        r = subprocess.run(["pg_restore", "--no-owner", "--no-privileges", "--dbname", db.server_dsn(s, tmp),
                            str(path)], capture_output=True, text=True)
        with psycopg.connect(db.server_dsn(s, tmp)) as c:
            have = [x[0] for x in c.execute(q("metadata.columns")).fetchall()]
            if not have:
                raise WaveError(f"{path.name}: no table public.info_financiere in the dump ({r.stderr.strip()[:300]})")
            if sorted(have) != sorted(columns):
                raise WaveError(f"{path.name}: info_financiere in the dump has other columns than the corpus table")
            return [tuple(row) for row in c.execute(
                sql.SQL("SELECT {} FROM info_financiere").format(sql.SQL(", ").join(map(sql.Identifier, columns))))]
    finally:
        with psycopg.connect(db.server_dsn(s, "postgres"), autocommit=True) as c:
            c.execute(q("waves.drop_restore_database", database=tmp))


def _is_dump(path: Path) -> bool:
    with open(path, "rb") as f:
        head = f.read(512)
    return head.startswith(b"PGDMP") or (len(head) > 262 and head[257:262] == b"ustar")


def load(s: Settings, metadata: Path, originals: Path | None = None, dry_run: bool = False,
         seed: bool = True) -> dict:
    """Load one delivery: its metadata into info_financiere (insert if absent), its files into the corpus directory,
    the metadata file into metadata_dir, and its new rows into document_waves as the next wave; late files of earlier
    waves join that wave (A16). Everything is checked before anything is written or moved; running it again changes
    nothing. dry_run: report only. seed: add the new issuers to the profile's registry (existing entities keep their
    name)."""
    metadata = metadata.resolve()
    pdf_dir = s.documents_dir.resolve()
    meta_dir = s.resolve(s.corpus["metadata_dir"]).resolve()
    originals = originals.resolve() if originals else None
    if originals == pdf_dir:
        originals = None                                     # files already in place: nothing to move
    if not metadata.is_file():
        raise WaveError(f"metadata file not found: {metadata}")
    if originals and not originals.is_dir():
        raise WaveError(f"originals directory not found: {originals}")
    ensure_table(s)
    with corpus_connect(s) as c:
        columns = [r["column_name"] for r in c.execute(q("metadata.columns")).fetchall()]
    kind = "pg_dump" if _is_dump(metadata) else "csv"
    rows = read_dump_rows(s, metadata, columns) if kind == "pg_dump" else read_csv_rows(metadata, columns)

    report: dict = {"metadata_file": metadata.name, "format": kind, "dry_run": dry_run}
    with corpus_connect(s) as c:
        c.execute(q("metadata.stage_create"))
        with c.cursor().copy(q("metadata.stage_copy")) as cp:
            for r in rows:
                cp.write_row(r)
        report |= dict(c.execute(q("metadata.stage_counts")).fetchone())
        conflicts = [r["recordid"] for r in c.execute(q("metadata.stage_conflicts")).fetchall()]
        if conflicts:
            raise WaveError(f"{len(conflicts)} records appear with different values in {metadata.name}, e.g. "
                            f"{conflicts[:5]}; nothing loaded")
        report |= dict(c.execute(q("metadata.stage_overlap")).fetchone())
        new = c.execute(q("metadata.stage_new")).fetchall()
        late = c.execute(q("metadata.waves_late_candidates")).fetchall()
        wave = c.execute(q("metadata.waves_max")).fetchone()["wave"] + 1

        # files to move: those named by the file's records (new or already loaded) and by late rows, when found in the
        # originals directory; a name already in the corpus directory must have the same content
        names = ({Path(r["file"]).name for r in c.execute(q("metadata.stage_files")).fetchall() if r["file"]}
                 | {r["file_name"] for r in late})
        moves, identical, clashes = [], [], []
        if originals:
            for n in sorted(names):
                src, dst = originals / n, pdf_dir / n
                if not src.is_file():
                    continue
                if dst.exists():
                    (identical if _sha256(src) == _sha256(dst) else clashes).append(n)
                else:
                    moves.append(n)
            report["files_not_in_metadata"] = len({p.name for p in originals.iterdir() if p.is_file()} - names)
        meta_dst = meta_dir / metadata.name
        meta_move = metadata.parent != meta_dir
        if meta_move and meta_dst.exists() and _sha256(meta_dst) != _sha256(metadata):
            clashes.append(f"{meta_dir.name}/{metadata.name}")
        if clashes:
            raise WaveError(f"{len(clashes)} files already exist with other content: {clashes[:10]}; nothing loaded")
        report |= {"files_to_move": len(moves), "files_identical_already_there": len(identical)}

        staged = originals if dry_run else None              # in a dry run the files are still in the originals
        if not dry_run:
            for n in moves:
                shutil.move(str(originals / n), str(pdf_dir / n))
        wrows = [file_row(pdf_dir, r["recordid"], r["file"], wave, metadata.name, also_in=staged) for r in new]
        arrived = [r for r in late if (pdf_dir / r["file_name"]).is_file()
                   or bool(staged and (staged / r["file_name"]).is_file())]
        if not wrows and not arrived:
            wave = None
        report |= {"wave": wave, "new_records": len(wrows), "new_with_file": sum(r["has_file"] for r in wrows),
                   "new_without_file": sum(not r["has_file"] for r in wrows),
                   "late_files": [{"recordid": r["recordid"], "file": r["file_name"], "first_wave": r["wave"]}
                                  for r in arrived]}
        report["inserted"] = c.execute(q("metadata.stage_insert")).rowcount
        with c.cursor() as cur:
            if wrows:
                cur.executemany(q("metadata.waves_insert"), wrows)
            for r in arrived:
                cur.execute(q("metadata.waves_move_late"), {"wave": wave, "recordid": r["recordid"]})
        if dry_run:
            c.rollback()
        else:
            c.commit()

    if not dry_run and meta_move:
        meta_dir.mkdir(parents=True, exist_ok=True)
        if meta_dst.exists():
            report["metadata_file_moved"] = "an identical file is already in metadata_dir; source left in place"
        else:
            shutil.move(str(metadata), str(meta_dst))
            report["metadata_file_moved"] = str(meta_dst)
    if seed and not dry_run and wave is not None:
        from agentee.ingest import load_metadata, seed_issuers
        with db.connect(s) as conn:
            report["new_issuers_in_profile"] = seed_issuers(conn, load_metadata(s))
            conn.commit()
    return report
