"""Build step W5: sampling of a corpus wave (agentee.sample_wave). Unit test of the allocation,
and an end-to-end run on a throwaway corpus database and run schema with a fake embedder (no model is loaded).
Run: ../.venv/bin/python -m pytest tests/test_sample_wave.py
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import numpy as np
import psycopg
import pytest

from agentee import db, registry, waves
from agentee.config import load_settings
from agentee.queries import q
from agentee.sample_wave import SampleError, allocate_wave, run
from conftest import write_config


# ---------------------------------------------------------------- allocation
def _c(i, issuer, year, score, core=True):
    return {"chunk_id": f"c{i:03d}", "issuer": issuer, "year": year, "score": score, "core": core}


def test_allocation_counts_earlier_picks_and_gives_tail_no_minimum():
    chunks = ([_c(i, "A", 2020, 0.1 + i / 100) for i in range(10)] +          # core cell, low scores
              [_c(20 + i, "B", 2021, 0.2) for i in range(10)] +                # core cell, 6 picked earlier
              [_c(40 + i, "T", 2021, 0.9, core=False) for i in range(10)])     # tail cell, high scores
    cells, per_cell = allocate_wave(chunks, 14, 8, {("B", 2021): 6})
    assert (cells, per_cell) == (2, 7)                                       # 14 // 2 cells
    by = lambda iss, how: sum(c["issuer"] == iss and c.get("picked_by") == how for c in chunks)   # noqa: E731
    assert by("A", "cell_minimum") == 7 and by("B", "cell_minimum") == 1      # 7 - 6 earlier
    assert by("T", "cell_minimum") == 0 and by("T", "score") == 6             # tail: by score only
    assert sum(bool(c.get("picked_by")) for c in chunks) == 14
    assert {c["chunk_id"] for c in chunks if c["issuer"] == "A" and c.get("picked_by")} == \
        {f"c{i:03d}" for i in range(3, 10)}                                  # the cell's best


# ---------------------------------------------------------------- end to end
CAR = ("véhicule", "voiture", "batterie", "automobile", "pneumatique", "vehicle", "car ", "tyre")
REL = ("partenariat", "accord", "acquisition", "coentreprise", "contrat", "partnership", "agreement")


def fake_embed(texts):
    rows = []
    for t in texts:
        low = t.lower()
        v = np.array([1.0 if any(w in low for w in CAR) else 0.0, 1.0 if any(w in low for w in REL) else 0.0, 0.3])
        rows.append(v / np.linalg.norm(v))
    return np.array(rows)


CAR_TEXT = "Le constructeur automobile présente une nouvelle voiture électrique et sa batterie. " * 12
REL_TEXT = "Un accord de partenariat est signé entre les deux sociétés du groupe. " * 12
BANK_TEXT = "La banque publie ses comptes trimestriels et le produit net bancaire progresse. " * 12
NAME_TEXT = "La banque finance un projet industriel avec Michelin dans la région lyonnaise. " * 12

# doc_id, issuer (LEI), issuer name, date, language, subtype, wave, text (None: no file)
DOCS = [
    ("W1A", "LEICORE00", "CORE MOTORS", "2021-03-01", "Français", "Communiqué", 1, CAR_TEXT),
    ("W1B", "LEICORE00", "CORE MOTORS", "2021-05-01", "Français", "Communiqué", 1, REL_TEXT),
    ("W1LATE", "LEICORE00", "CORE MOTORS", "2025-11-20", "Français", "Communiqué", 1, None),   # file comes in wave 2
    ("W2C1", "LEICORE00", "CORE MOTORS", "2022-01-10", "Français", "Communiqué", 2, CAR_TEXT),
    ("W2C2", "LEICORE00", "CORE MOTORS", "2021-05-01", "Anglais", "Communiqué", 2, REL_TEXT),  # pair of W1B
    ("W2S1", "LEISUPPL0", "SUPPLIER SA", "2022-02-01", "Français", "Communiqué", 2, REL_TEXT),  # core by config
    ("W2T1", "LEIBANK00", "SOME BANK", "2022-03-01", "Français", "Communiqué", 2, BANK_TEXT),   # tail, no gate
    ("W2T2", "LEIBANK00", "SOME BANK", "2022-04-01", "Français", "Communiqué", 2, NAME_TEXT),   # tail, name gate
    ("W2T3", "LEIBANK00", "SOME BANK", "2022-05-01", "Français", "Communiqué", 2, CAR_TEXT),    # tail, cue gate
    ("W2T4", "LEIBANK00", "SOME BANK", "2022-06-01", "Français", "Communiqué", 2,
     "La banque SOME BANK et Some Bank Group publient leurs résultats annuels du groupe bancaire. " * 12),  # own name
    ("W2D", "LEIBANK00", "SOME BANK", "2022-07-01", "Français", "Total du nombre de droits de vote et du capital", 2,
     BANK_TEXT),                                                                            # dropped subtype
    ("W2F", "LEIBANK00", "SOME BANK", "2022-08-01", "Français", "Communiqué", 2, ""),       # docling failed
]


@pytest.fixture
def wave_env(tmp_path):
    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    name = f"zz_{uuid.uuid4().hex[:8]}"
    corpus = f"zz_corpus_{uuid.uuid4().hex[:8]}"
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()

    def m(raw):
        raw["corpora"]["car_manufacture"].update(metadata_db=corpus, pdf_dir=str(pdfs))
        raw["sampling"].update(core_issuers=["LEISUPPL0"], rate=0.5, min_per_cell=1)
    s = load_settings(name, write_config(tmp_path / "cfg", m, add_profile=name, registry=f"{name}_registry"))
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{corpus}"')
    with psycopg.connect(db.server_dsn(s, corpus), autocommit=True) as c:
        c.execute("CREATE TABLE info_financiere (recordid text PRIMARY KEY, fichierdecontenu_inf_fic_nom text, "
                  "identificationsociete_iso_nom_soc text, uin_dat_amf timestamptz, informationdeposee_inf_tit_inf "
                  "text, identificationsociete_iso_cd_isi text, identificationsociete_iso_cd_lei text, "
                  "informationdeposee_inf_lng_inf text, sous_type_d_information text, url_de_recuperation text)")
        c.execute("CREATE TABLE gleif_equivalences (isin text, lei text)")
        for d, lei, iss, day, lang, sub, wave, text in DOCS:
            c.execute("INSERT INTO info_financiere VALUES (%s, %s, %s, %s, 'titre', NULL, %s, %s, %s, '')",
                      (f"r{d}", f"{d}.pdf", iss, day, lei, lang, sub))
    for d, lei, iss, day, lang, sub, wave, text in DOCS:
        if text is not None and wave == 1:
            _pdf(pdfs, d, text)
    waves.backfill_wave1(s)                                 # wave 1: the rows without wave 2's
    with psycopg.connect(db.server_dsn(s, corpus), autocommit=True) as c:
        c.execute("DELETE FROM document_waves WHERE doc_id LIKE 'W2%%'")
    for d, lei, iss, day, lang, sub, wave, text in DOCS:
        if text is not None and wave == 2:
            _pdf(pdfs, d, text)
    _pdf(pdfs, "W1LATE", CAR_TEXT)                           # the late file arrives
    with psycopg.connect(db.server_dsn(s, corpus), autocommit=True) as c:
        with c.cursor() as cur:
            cur.executemany(q("metadata.waves_insert"),
                            [waves.file_row(pdfs, f"r{d}", f"{d}.pdf", 2, "m.csv") for d, *_, w, t in DOCS if w == 2])
        c.execute("UPDATE document_waves SET wave = 2, late_file = 1 WHERE doc_id = 'W1LATE'")
        c.execute("UPDATE document_waves SET docling = 'failed' WHERE doc_id = 'W2F'")

    db.ensure_database(s)
    with db.connect(s) as c:
        registry.register_all(c, s)
        c.commit()
    db.init_schema(s)
    with db.connect(s) as c:                                 # wave 1's sample and graph, as qwen_full's
        for d, lei, iss, day, lang, sub, wave, text in DOCS:
            if wave == 1:
                c.execute(q("sample.document_insert"), {
                    "doc_id": d, "issuer": lei, "year": int(day[:4]), "language": lang, "info_type": sub,
                    "chars": 0 if text is None else len(text), "decision": "no_pdf" if text is None else "candidate",
                    "pair_of": None})
        c.execute(q("sample.chunk_insert"), {"chunk_id": "W1A_c0", "doc_id": "W1A", "issuer": "LEICORE00",
                                             "year": 2021, "chars": 10, "score": 0.5, "picked_by": "cell_minimum",
                                             "subset_of": None})
        for eid, nm, lei in (("org_mich", "Michelin", None), ("iss:LEIBANK00", "SOME BANK", "LEIBANK00"),
                             ("org_bank", "Some Bank", None)):                 # the issuer again, from mentions
            c.execute("INSERT INTO entities (entity_id, layer, cls, name, naming, is_issuer, lei) "
                      "VALUES (%s, 'org', 'Firm', %s, 'named', %s, %s)", (eid, nm, lei is not None, lei))
            c.execute("INSERT INTO graph_nodes (uid, entity_id, layer, labels, name, cls, naming, is_issuer, lei) "
                      "VALUES (%s, %s, 'org', '{Firm}', %s, 'Firm', 'named', %s, %s)",
                      (f"{name}:{eid}", eid, nm, lei is not None, lei))
        c.execute("INSERT INTO entity_aliases (entity_id, alias, norm, source) VALUES "
                  "('iss:LEIBANK00', 'Some Bank Group', 'some bank group', 'mention')")
        c.commit()
    yield s, name, corpus, tmp_path
    with db.connect(s, autocommit=True) as c:
        c.execute(q("run.drop_schema", run=name))
        c.execute(q("registry.drop", registry=s.registry_schema))
    with psycopg.connect(db.server_dsn(s0, "postgres"), autocommit=True) as c:
        c.execute(f'DROP DATABASE "{corpus}"')


def _pdf(pdfs, doc_id, text):
    (pdfs / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 fake")
    if not text:                                             # a broken download: no docling output
        return
    paras = [text[i:i + 400] for i in range(0, len(text), 400)]
    waves.write_extracted_csv(pdfs / f"{doc_id}_extracted.csv",
                              [[i, "text", p, 1] for i, p in enumerate(paras)], f"{doc_id}.pdf")


def _rows(s, sql):
    with db.connect(s) as c:
        return c.execute(sql).fetchall()


def test_wave_sampling_end_to_end(wave_env):
    s, name, corpus, tmp = wave_env
    out = tmp / "out"
    r = run(s, 2, dry_run=True, embed=fake_embed, out_dir=out)
    assert _rows(s, "SELECT count(*) AS n FROM sample_documents WHERE wave = 2")[0]["n"] == 0     # nothing written
    rep = json.loads((out / "sample_report.json").read_text())
    assert rep["documents"] == {"candidate": 7, "language_pair": 1, "dropped_type": 1, "docling_failed": 1}
    assert rep["late_files"] == ["W1LATE"] and rep["language_pairs_with_earlier_waves"] == 1
    assert (out / "sample_report.md").read_text().startswith("# Wave 2 sampling report (dry run)")
    assert rep["scored_now"] == rep["candidate_chunks"]
    assert run(s, 2, dry_run=True, embed=lambda t: 1 / 0, out_dir=out)["candidate_chunks"]      # cache: no embedding

    r = run(s, 2, embed=fake_embed, out_dir=out)
    docs = {x["doc_id"]: x for x in _rows(s, "SELECT * FROM sample_documents")}
    assert docs["W1A"]["wave"] == 1 and docs["W1LATE"]["wave"] == 2 and docs["W1LATE"]["decision"] == "candidate"
    assert docs["W2C2"]["decision"] == "language_pair" and docs["W2C2"]["pair_of"] == "W1B"
    assert docs["W2F"]["decision"] == "docling_failed"
    assert {d: docs[d]["issuer_class"] for d in ("W2C1", "W2S1", "W2T1")} == {"W2C1": "core", "W2S1": "core",
                                                                              "W2T1": "tail"}
    rows = _rows(s, "SELECT doc_id, picked_by, gate, score FROM sample_chunks WHERE wave = 2")
    assert {x["gate"] for x in rows} == {None}                                # no filter on tail content
    picked = [x for x in rows if x["picked_by"]]
    assert len(picked) == r["budget"] == round(0.5 * rep["candidate_chunks"])
    best_tail = max((x for x in rows if x["doc_id"].startswith("W2T")), key=lambda x: x["score"])
    assert best_tail["picked_by"] == "score"                                  # tail competes on the score
    assert {x["picked_by"] for x in rows if x["doc_id"] == "W2S1"} >= {"cell_minimum"}   # core cell minimum
    assert _rows(s, "SELECT count(*) AS n FROM sample_chunks WHERE wave = 1")[0]["n"] == 1        # wave 1 untouched
    assert json.loads((out / "allowed_changes.json").read_text()) == {f"{name}.sample_documents": ["W1LATE"]}

    with db.connect(s) as c:                                        # once ingested, a wave is frozen
        c.execute("INSERT INTO documents (doc_id, published_at, domain_id) VALUES ('W2C1', now(), 'automotive')")
        c.commit()
    with pytest.raises(SampleError, match="already ingested"):
        run(s, 2, embed=fake_embed, out_dir=out)


def test_test_sample_extends_by_wave_and_runs_in_wave_order(wave_env, tmp_path):
    """W6: qwen_test-like extension with whole documents of wave 2, and the (wave, date) order of the pipeline."""
    from agentee.sample import run_test

    s, name, corpus, tmp = wave_env
    run(s, 2, embed=fake_embed, out_dir=tmp / "out")
    test = f"{name}t"

    def m(raw):
        raw["corpora"]["car_manufacture"].update(s.corpus)
        raw["profiles"][test] = dict(raw["profiles"][name])
    st = load_settings(test, write_config(tmp_path / "cfg_t", m, add_profile=name, registry=s.registry_schema))
    with db.connect(st) as c:
        registry.register_all(c, st)
        c.commit()
    db.init_schema(st)
    try:
        r = run_test(st, name, 1)                                      # a wave-1 test first (its one picked chunk)
        assert r["by_wave"] == {1: {"documents": 1, "chunks": 1}}
        r = run_test(st, name, 4, extend=True, wave=2)                 # then whole wave-2 documents, about 4 chunks
        assert r["kept_documents"] == 1 and r["by_wave"][1] == {"documents": 1, "chunks": 1}
        assert 0 < r["by_wave"][2]["chunks"] <= 4
        rows = _rows(st, "SELECT doc_id, wave, issuer_class FROM sample_documents ORDER BY doc_id")
        assert {x["wave"] for x in rows} == {1, 2} and all(x["issuer_class"] in ("core", "tail") for x in rows)
        assert run_test(st, name, 4, extend=True, wave=2)["new_documents"] == 0      # idempotent
        with pytest.raises(SystemExit, match="no sample for wave 3"):
            run_test(st, name, 4, extend=True, wave=3)

        with db.connect(st) as c:                                      # a wave-2 document dated before wave 1's
            for d, day in (("W1A", "2021-03-01"), (rows[-1]["doc_id"], "2015-01-01")):
                c.execute("INSERT INTO documents (doc_id, published_at, domain_id) VALUES (%s, %s, 'automotive')",
                          (d, day))
            c.commit()
            order = [x["doc_id"] for x in c.execute(q("documents.list_by_date"))]
        assert order[0] == "W1A"                                       # wave first, then date
    finally:
        with db.connect(st, autocommit=True) as c:
            c.execute(q("run.drop_schema", run=test))
