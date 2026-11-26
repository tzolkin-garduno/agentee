"""Corpus waves, step W2 (work plan §8): document_waves and the in-place migration of the sample tables."""
from __future__ import annotations

import uuid

import psycopg
import pytest

from agentee import db, waves
from agentee.config import load_settings
from agentee.queries import q
from conftest import write_config


def test_file_row(tmp_path):
    (tmp_path / "A_1.pdf").write_bytes(b"%PDF")
    (tmp_path / "A_1_extracted.csv").write_text("index_in_doc;label;text;page_num\n")
    (tmp_path / "B_2.pdf").write_bytes(b"%PDF")
    a = waves.file_row(tmp_path, "r1", "ECO/2020/01/A_1.pdf", 1, None)
    assert a == {"recordid": "r1", "doc_id": "A_1", "file_name": "A_1.pdf", "wave": 1, "metadata_file": None,
                 "has_file": True, "docling": "existing_csv"}
    b = waves.file_row(tmp_path, "r2", "B_2.pdf", 2, "m.csv")
    assert b["has_file"] and b["docling"] is None and b["metadata_file"] == "m.csv"
    c = waves.file_row(tmp_path, "r3", "X/C_3.pdf", 2, "m.csv")          # failed or faulty download
    assert not c["has_file"] and c["docling"] is None and c["doc_id"] == "C_3"
    d = waves.file_row(tmp_path, "r4", None, 2, None)
    assert d["file_name"] is None and not d["has_file"] and d["doc_id"] == "r4"


@pytest.fixture
def temp_corpus(tmp_path):
    """A throwaway corpus database with a minimal info_financiere, and a profile pointing to it."""
    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    name = f"zz_corpus_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    for stem in ("D_1", "D_2"):
        (pdfs / f"{stem}.pdf").write_bytes(b"%PDF")
    (pdfs / "D_1_extracted.csv").write_text("x")

    def m(raw):
        raw["corpora"]["car_manufacture"]["metadata_db"] = name
        raw["corpora"]["car_manufacture"]["pdf_dir"] = str(pdfs)
    s = load_settings("qwen_test", write_config(tmp_path / "cfg", m))
    with psycopg.connect(db.server_dsn(s, name), autocommit=True) as c:
        c.execute("CREATE TABLE info_financiere (recordid text PRIMARY KEY, fichierdecontenu_inf_fic_nom text)")
        c.execute("INSERT INTO info_financiere VALUES ('r1', 'ECO/D_1.pdf'), ('r2', 'ECO/D_2.pdf'), "
                  "('r3', 'ECO/D_3.pdf')")
    yield s, name
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}"')


def test_backfill_wave1_once(temp_corpus):
    s, name = temp_corpus
    r = waves.backfill_wave1(s)
    # D_1: PDF + existing CSV; D_2: PDF without CSV, so it was not there for wave 1 (late file, A16); D_3: no file
    assert r == {"recorded": 3, "with_file": 1, "existing_csv": 1}
    with psycopg.connect(db.server_dsn(s, name), autocommit=True) as c:
        c.execute("INSERT INTO info_financiere VALUES ('r4', 'ECO/D_4.pdf')")        # e.g. inserted by hand later
    assert waves.backfill_wave1(s) == {"recorded": 0, "already": 3}             # never taken for wave 1
    [summ] = waves.summary(s)
    assert (summ["wave"], summ["rows"], summ["with_file"], summ["existing_csv"]) == (1, 3, 1, 1)


def test_sample_tables_migrate_in_place(temp_run):
    """A run created before W2 (no wave columns) gets them on init; its rows become wave 1, core, no gate."""
    s = temp_run
    with db.connect(s, autocommit=True) as c:
        for t, col in (("sample_documents", "wave"), ("sample_documents", "issuer_class"),
                       ("sample_chunks", "wave"), ("sample_chunks", "gate")):
            c.execute(f'ALTER TABLE "{s.schema}".{t} DROP COLUMN {col}')
        c.execute(q("sample.document_insert"), {"doc_id": "D", "issuer": "I", "year": 2020, "language": "Français",
                                                "info_type": "t", "chars": 10, "decision": "candidate",
                                                "pair_of": None})
        c.execute(q("sample.chunk_insert"), {"chunk_id": "D:0000", "doc_id": "D", "issuer": "I", "year": 2020,
                                             "chars": 10, "score": 0.5, "picked_by": "score", "subset_of": None})
    db.init_schema(s)
    db.init_schema(s)                                                            # idempotent
    with db.connect(s, autocommit=True) as c:
        d = c.execute("SELECT wave, issuer_class FROM sample_documents").fetchone()
        ch = c.execute("SELECT wave, gate FROM sample_chunks").fetchone()
        assert (d["wave"], d["issuer_class"]) == (1, "core") and (ch["wave"], ch["gate"]) == (1, None)
        with pytest.raises(psycopg.errors.CheckViolation):
            c.execute("UPDATE sample_documents SET issuer_class = 'other'")
        with pytest.raises(psycopg.errors.CheckViolation):
            c.execute("UPDATE sample_chunks SET gate = 'other'")


# ---------------------------------------------------------------- wave load (step W3)
@pytest.fixture
def corpus3(tmp_path):
    """Throwaway corpus database (3 columns, one a timestamp), corpus and metadata directories, an originals
    directory; wave 1 recorded with r1 (file + CSV) and r2 (late: its PDF has no CSV yet, no file at all here)."""
    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    name = f"zz_corpus_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    pdfs, meta, orig = tmp_path / "pdfs", tmp_path / "meta", tmp_path / "orig"
    for d in (pdfs, orig):
        d.mkdir()
    (pdfs / "F_1.pdf").write_bytes(b"one")
    (pdfs / "F_1_extracted.csv").write_text("x")

    def m(raw):
        raw["corpora"]["car_manufacture"].update(metadata_db=name, pdf_dir=str(pdfs), metadata_dir=str(meta))
    s = load_settings("qwen_test", write_config(tmp_path / "cfg", m))
    with psycopg.connect(db.server_dsn(s, name), autocommit=True) as c:
        c.execute("CREATE TABLE info_financiere (recordid text PRIMARY KEY, fichierdecontenu_inf_fic_nom text, "
                  "uin_dat_amf timestamptz)")
        c.execute("INSERT INTO info_financiere VALUES ('r1', 'X/F_1.pdf', '2020-01-01T10:00:00+01:00'), "
                  "('r2', 'X/F_2.pdf', '2021-01-01T10:00:00+01:00')")
    waves.backfill_wave1(s)
    yield s, name, pdfs, meta, orig
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}"')


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _state(s, name, pdfs):
    with psycopg.connect(db.server_dsn(s, name)) as c:
        info = c.execute("SELECT recordid, fichierdecontenu_inf_fic_nom, uin_dat_amf FROM info_financiere "
                         "ORDER BY 1").fetchall()
        w = c.execute("SELECT recordid, wave, has_file, late_file, metadata_file FROM document_waves "
                      "ORDER BY 1").fetchall()
    return info, w, sorted(p.name for p in pdfs.iterdir())


def test_wave_load_csv(corpus3, tmp_path):
    s, name, pdfs, meta, orig = corpus3
    (orig / "F_3.pdf").write_bytes(b"three")
    (orig / "F_2.pdf").write_bytes(b"two")                   # the late file of wave 1 arrives
    (orig / "F_1.pdf").write_bytes(b"one")                   # identical to the one already there
    (orig / "other.txt").write_text("not in the metadata")
    f = _write(tmp_path / "delivery.csv", [
        "uin_dat_amf;recordid;fichierdecontenu_inf_fic_nom",  # other column order, ';'
        "2022-05-01T08:30:00+02:00;r3;X/F_3.pdf",
        "2022-05-01T08:30:00+02:00;r3;X/F_3.pdf",            # identical duplicate row
        "2022-06-01T08:30:00+02:00;r4;X/F_4.pdf",            # failed download: no file
        "NULL;r5;",                                          # NULL and empty cells
        "2020-01-01T10:00:00+01:00;r1;X/F_1.pdf"])           # already in the table
    before = _state(s, name, pdfs)
    dry = waves.load(s, f, orig, dry_run=True, seed=False)
    assert _state(s, name, pdfs) == before and f.exists() and (orig / "F_3.pdf").exists()   # nothing written
    r = waves.load(s, f, orig, seed=False)
    for k in ("wave", "new_records", "new_with_file", "new_without_file", "inserted", "files_to_move"):
        assert r[k] == dry[k]
    assert (r["rows"], r["records"], r["distinct_rows"], r["overlap"], r["differing"]) == (5, 4, 4, 1, 0)
    assert (r["wave"], r["new_records"], r["new_with_file"], r["new_without_file"], r["inserted"]) == (2, 3, 1, 2, 3)
    assert (r["files_to_move"], r["files_identical_already_there"], r["files_not_in_metadata"]) == (2, 1, 1)
    assert r["late_files"] == [{"recordid": "r2", "file": "F_2.pdf", "first_wave": 1}]
    info, w, files = _state(s, name, pdfs)
    assert [x[0] for x in info] == ["r1", "r2", "r3", "r4", "r5"] and info[4][2] is None
    assert w == [("r1", 1, True, None, None), ("r2", 2, True, 1, None), ("r3", 2, True, None, "delivery.csv"),
                 ("r4", 2, False, None, "delivery.csv"), ("r5", 2, False, None, "delivery.csv")]
    assert files == ["F_1.pdf", "F_1_extracted.csv", "F_2.pdf", "F_3.pdf"]
    assert (meta / "delivery.csv").exists() and not f.exists() and (orig / "other.txt").exists()
    # again, from where the metadata file now is: nothing changes
    again = waves.load(s, meta / "delivery.csv", orig, seed=False)
    assert again["wave"] is None and again["inserted"] == 0 and again["late_files"] == []
    assert _state(s, name, pdfs) == (info, w, files)


def test_wave_load_refuses_before_writing(corpus3, tmp_path):
    s, name, pdfs, meta, orig = corpus3
    before = _state(s, name, pdfs)
    (orig / "F_1.pdf").write_bytes(b"other content")         # clash with the corpus file
    (orig / "F_3.pdf").write_bytes(b"three")
    f = _write(tmp_path / "d.csv", ["recordid;fichierdecontenu_inf_fic_nom;uin_dat_amf",
                                    "r3;X/F_3.pdf;2022-05-01", "r1;X/F_1.pdf;2020-01-01T10:00:00+01:00"])
    with pytest.raises(waves.WaveError, match="already exist with other content"):
        waves.load(s, f, orig, seed=False)
    assert _state(s, name, pdfs) == before and (orig / "F_3.pdf").exists() and f.exists()
    g = _write(tmp_path / "g.csv", ["recordid;fichierdecontenu_inf_fic_nom;uin_dat_amf",
                                    "r3;X/F_3.pdf;2022-05-01", "r3;X/F_9.pdf;2022-05-01"])
    with pytest.raises(waves.WaveError, match="different values"):
        waves.load(s, g, None, seed=False)
    h = _write(tmp_path / "h.csv", ["recordid;fichierdecontenu_inf_fic_nom", "r3;X/F_3.pdf"])
    with pytest.raises(waves.WaveError, match="columns differ"):
        waves.load(s, h, None, seed=False)
    assert _state(s, name, pdfs) == before


def test_wave_load_pg_dump(corpus3, tmp_path):
    """A pg_dump of info_financiere is restored into a throwaway database, never onto the corpus table."""
    import subprocess
    s, name, pdfs, meta, orig = corpus3
    src = f"zz_src_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(db.server_dsn(s, "postgres"), autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{src}"')
    try:
        with psycopg.connect(db.server_dsn(s, src), autocommit=True) as c:
            c.execute("CREATE TABLE info_financiere (recordid text PRIMARY KEY, fichierdecontenu_inf_fic_nom text, "
                      "uin_dat_amf timestamptz)")
            c.execute("INSERT INTO info_financiere VALUES ('r1', 'X/F_1.pdf', '2020-01-01T10:00:00+01:00'), "
                      "('r6', 'X/F_6.pdf', '2023-03-03T09:00:00+01:00')")
        dump = tmp_path / "delivery.dump"
        subprocess.run(["pg_dump", "-Fc", "-t", "info_financiere", "-f", str(dump), db.server_dsn(s, src)], check=True)
        r = waves.load(s, dump, None, seed=False)
        assert (r["format"], r["wave"], r["new_records"], r["inserted"], r["overlap"]) == ("pg_dump", 2, 1, 1, 1)
        with psycopg.connect(db.server_dsn(s, "postgres")) as c:
            assert not c.execute("SELECT 1 FROM pg_database WHERE datname LIKE 'zz_wave_restore_%'").fetchall()
    finally:
        with psycopg.connect(db.server_dsn(s, "postgres"), autocommit=True) as c:
            c.execute(f'DROP DATABASE "{src}"')


# ---------------------------------------------------------------- wave docling (step W4)
class _Label:
    def __init__(self, v):
        self.value = v


class _Prov:
    def __init__(self, p):
        self.page_no = p


class _Item:
    def __init__(self, label, text, page):
        self.label, self.text, self.prov = _Label(label), text, [_Prov(page)]


class _Doc:
    def __init__(self, items, pages):
        self._items, self.pages = items, {i + 1: None for i in range(pages)}

    def iterate_items(self):
        return [(it, 1) for it in self._items]


class _FakeConverter:
    """Stands for docling: a PDF whose content is b'bad' cannot be read."""
    def __init__(self):
        self.calls = []

    def convert(self, pdf):
        self.calls.append(pdf.name)
        if pdf.read_bytes() == b"bad":
            raise RuntimeError("cannot open")
        items = [_Item("section_header", "Titre; avec point-virgule", 1), _Item("text", 'Un "texte"\nsur deux lignes', 1),
                 _Item("table", "| a | b |", 2), _Item("list_item", "point", 2)]
        return type("R", (), {"document": _Doc(items, 2)})()


@pytest.fixture
def corpus_dl(tmp_path):
    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    name = f"zz_corpus_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    (pdfs / "OLD.pdf").write_bytes(b"old")
    (pdfs / "OLD_extracted.csv").write_text("kept as it is")
    for n, content in (("A", b"a"), ("B", b"bad"), ("C", b"c"), ("Z", b"z")):
        (pdfs / f"{n}.pdf").write_bytes(content)
    (pdfs / "Y.zip").write_bytes(b"zip")

    def m(raw):
        raw["corpora"]["car_manufacture"].update(metadata_db=name, pdf_dir=str(pdfs))
    s = load_settings("qwen_test", write_config(tmp_path / "cfg", m))
    drop = s.raw["sampling"]["drop_subtypes"][0]
    with psycopg.connect(db.server_dsn(s, name), autocommit=True) as c:
        c.execute("CREATE TABLE info_financiere (recordid text PRIMARY KEY, fichierdecontenu_inf_fic_nom text, "
                  "uin_dat_amf timestamptz, sous_type_d_information text)")
        c.execute("INSERT INTO info_financiere VALUES ('r0', 'OLD.pdf', '2019-01-01', 'Informations privilégiées')")
    waves.backfill_wave1(s)
    with psycopg.connect(db.server_dsn(s, name), autocommit=True) as c:
        c.execute("INSERT INTO info_financiere VALUES "
                  "('ra', 'X/A.pdf', '2022-02-01', 'Informations privilégiées'), "
                  "('rb', 'X/B.pdf', '2022-01-01', NULL), "
                  "('rc', 'X/C.pdf', '2022-03-01', 'Informations privilégiées'), "
                  "('rz', 'X/Z.pdf', '2022-04-01', %s), ('ry', 'X/Y.zip', '2022-05-01', NULL), "
                  "('rx', 'X/X.pdf', '2022-06-01', NULL)", (drop,))
        rows = [waves.file_row(pdfs, r, f, 2, "m.csv") for r, f in
                (("ra", "A.pdf"), ("rb", "B.pdf"), ("rc", "C.pdf"), ("rz", "Z.pdf"), ("ry", "Y.zip"), ("rx", "X.pdf"))]
        with c.cursor() as cur:
            cur.executemany(q("metadata.waves_insert"), rows)
    yield s, name, pdfs
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}"')


def test_wave_docling_resumable(corpus_dl):
    from agentee.ingest import docling_csv_items
    s, name, pdfs = corpus_dl
    conv = _FakeConverter()
    r = waves.docling_run(s, 2, limit=1, converter=conv, progress=lambda m: None)
    assert conv.calls == ["B.pdf", "B.pdf"] and (r["to_do"], r["done"], r["failed"]) == (3, 0, 1)   # oldest first,
    # OCR on then OCR off
    r = waves.docling_run(s, 2, converter=conv, progress=lambda m: None)                     # resumes
    assert conv.calls == ["B.pdf", "B.pdf", "A.pdf", "C.pdf"] and (r["to_do"], r["done"], r["failed"]) == (2, 2, 0)
    assert r["skipped"] == {"no_file": 1, "not_pdf": 1, "dropped_subtype": 1}
    assert waves.docling_run(s, 2, converter=conv, progress=lambda m: None)["to_do"] == 0
    r = waves.docling_run(s, 2, retry_failed=True, converter=conv, progress=lambda m: None)
    assert (r["to_do"], r["failed"]) == (1, 1) and conv.calls[-1] == "B.pdf"
    assert (pdfs / "OLD_extracted.csv").read_text() == "kept as it is"
    assert not (pdfs / "Z_extracted.csv").exists() and not (pdfs / "B_extracted.csv").exists()
    assert not list(pdfs.glob("*.part"))
    items, pages, _ = docling_csv_items(pdfs / "A.pdf", with_sha=False)     # what ingest will read
    assert [(i["label"], i["text"], i["page"]) for i in items] == [
        ("section_header", "Titre; avec point-virgule", 1), ("text", 'Un "texte"\nsur deux lignes', 1),
        ("table", "", 2), ("list_item", "point", 2)] and pages == 2
    with psycopg.connect(db.server_dsn(s, name)) as c:
        got = dict(c.execute("SELECT recordid, docling FROM document_waves").fetchall())
        err = c.execute("SELECT docling_error, docling_settings FROM document_waves WHERE recordid = 'rb'").fetchone()
    assert got == {"r0": "existing_csv", "ra": "docling", "rb": "failed", "rc": "docling", "rz": None, "ry": None,
                   "rx": None}
    assert err[0] == "OCR on: RuntimeError: cannot open; OCR off: RuntimeError: cannot open"
    assert err[1] == {"version": "2.145.0", "ocr": False, "table_structure": True,
                      "ocr_fallback": "OCR on failed: RuntimeError: cannot open"}


def test_docling_version_is_checked(corpus_dl):
    s, _, _ = corpus_dl
    with pytest.raises(waves.WaveError, match="the configuration asks for 0.0.1"):
        waves.make_converter({"version": "0.0.1", "ocr": True, "table_structure": True})


def test_shards_split_the_documents_once():
    ids = [f"{i:040x}" for i in range(1000)]
    parts = [[r for r in ids if waves.shard_of(r, 4) == k] for k in range(4)]
    assert sorted(sum(parts, [])) == sorted(ids) and all(200 < len(p) < 300 for p in parts)
    assert [waves.shard_of(r, 4) for r in ids] == [waves.shard_of(r, 4) for r in ids]   # stable


def test_wave_docling_shard(corpus_dl):
    s, name, pdfs = corpus_dl
    seen = []
    for k in range(2):
        conv = _FakeConverter()
        r = waves.docling_run(s, 2, converter=conv, progress=lambda m: None, shard=(k, 2))
        seen += conv.calls
        assert r["to_do_all"] == 3 and r["shard"] == k
    assert sorted(set(seen)) == ["A.pdf", "B.pdf", "C.pdf"] and len(seen) == 4  # each PDF in one shard (B twice:
    # OCR on, then off)


def test_split_even_balances_pages_and_keeps_order():
    items = list("abcdefgh")
    weights = [100, 1, 1, 1, 50, 50, 2, 2]
    parts = waves.split_even(items, weights, 4)
    assert sorted(sum(parts, [])) == items                                  # each item once
    assert all(p == sorted(p) for p in parts)                               # original (date) order kept
    loads = sorted(sum(weights[items.index(x)] for x in p) for p in parts)
    assert loads[-1] == 100 and loads[0] >= 2                               # the 100-page PDF alone, no idle worker
    assert waves.split_even(["a"], [3], 4) == [["a"], [], [], []]           # fewer items than workers


def test_wave_docling_only(corpus_dl):
    s, name, pdfs = corpus_dl
    conv = _FakeConverter()
    settled = []
    r = waves.docling_run(s, 2, converter=conv, progress=lambda m: None, only=["rb"],
                          on_settled=lambda row: settled.append(row["recordid"]))
    assert settled == ["rb"]                                                # failed counts as settled
    assert conv.calls == ["B.pdf", "B.pdf"] and r["to_do"] == 1 and r["to_do_all"] == 3
    conv = _FakeConverter()
    waves.docling_run(s, 2, converter=conv, progress=lambda m: None, only=["rb", "rc"])
    assert conv.calls == ["C.pdf"]                                          # B taken (failed): a restart takes only the rest


def test_wave_docling_falls_back_to_ocr_off(corpus_dl):
    s, name, pdfs = corpus_dl
    on, off = _FakeConverter(), _FakeConverter()
    off.convert = lambda pdf: (off.calls.append(pdf.name),
                               type("R", (), {"document": _Doc([_Item("text", "sans OCR", 1)], 1)})())[1]
    def on_convert(pdf):
        on.calls.append(pdf.name)
        if pdf.name == "B.pdf":
            raise RuntimeError("OCR crashed")
        return _FakeConverter.convert(_FakeConverter(), pdf)
    on.convert = on_convert
    r = waves.docling_run(s, 2, converter=on, converter_no_ocr=off, progress=lambda m: None)
    assert (r["done"], r["failed"], r["ocr_off"]) == (3, 0, 1) and off.calls == ["B.pdf"]
    with psycopg.connect(db.server_dsn(s, name)) as c:
        rows = dict(c.execute("SELECT recordid, docling_settings FROM document_waves WHERE docling = 'docling'").fetchall())
    assert rows["rb"] == {"version": "2.145.0", "ocr": False, "table_structure": True,
                          "ocr_fallback": "OCR on failed: RuntimeError: OCR crashed"}
    assert rows["ra"]["ocr"] is True and "ocr_fallback" not in rows["ra"]
    assert (pdfs / "B_extracted.csv").is_file()


def test_wave_docling_ocr_off_given_by_the_parent(corpus_dl):
    s, name, pdfs = corpus_dl
    on, off = _FakeConverter(), _FakeConverter()
    off.convert = lambda pdf: (off.calls.append(pdf.name),
                               type("R", (), {"document": _Doc([_Item("text", "sans OCR", 1)], 1)})())[1]
    r = waves.docling_run(s, 2, converter=on, converter_no_ocr=off, progress=lambda m: None, only=["rb"],
                          ocr_off=["rb"])
    assert on.calls == [] and off.calls == ["B.pdf"] and r["ocr_off"] == 1   # after crashes: straight to OCR off
    with psycopg.connect(db.server_dsn(s, name)) as c:
        st = c.execute("SELECT docling_settings FROM document_waves WHERE recordid = 'rb'").fetchone()[0]
    assert st["ocr"] is False and st["ocr_fallback"] == "worker crashed with OCR on"
