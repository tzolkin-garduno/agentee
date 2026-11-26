"""Command line: python -m agentee.cli --profile qwen_full <command>

  init     create the database, the profile schema and the Neo4j constraint; seed the issuer registry
  sample   pick the chunks to process within a chunk budget (config: sampling); before ingest
  ingest   docling + label filter + chunks for the given documents (default: every document of the corpus, or
           only those with a picked chunk when the profile has a sample)
  run      extraction -> resolution -> checks/verification -> commit (PostgreSQL mirror, then the graph engine),
           documents in date order, resumable
  commit   re-commit every verified document (mirror + engine), e.g. after a change of the commit code
  graph    rebuild | sync | check | prune: the engine's copy of the run from the PostgreSQL mirror; prune leaves out
           tail primitives no anchor reaches within pruning.max_hops (A19)
  wave     init | load | status: corpus waves (document_waves in the corpus database; wave 1 recorded once)
  status   per-document status and totals
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Optional

import typer
from tqdm import tqdm
from psycopg.types.json import Jsonb

from agentee import db, extract, graph, prune, resolve, verify
from agentee.config import load_settings
from agentee.ingest import ingest_document, load_metadata, seed_issuers
from agentee.queries import q

app = typer.Typer(add_completion=False, no_args_is_help=True)
STATE: dict = {}



@app.callback()
def main(profile: str = typer.Option(..., help="a profile of agentee/agentee.yaml"), config: Optional[str] = None):
    STATE["s"] = load_settings(profile, config)


def _log(cmd: str, summary: dict | None = None, run_id: int | None = None) -> int:
    s = STATE["s"]
    with db.connect(s, autocommit=True) as c:
        if run_id is None:
            return c.execute(q("runlog.insert"), {"command": cmd, "config": Jsonb(s.raw)}).fetchone()["run_log_id"]
        c.execute(q("runlog.finish"), {"summary": Jsonb(summary), "run_log_id": run_id})
        return run_id


def _record_time(run_id: int, doc_id: str, stage: str, started: datetime, wall: float, error: str | None = None) -> None:
    """Append one running_times row; model time and tokens are summed over the model calls made since `started`."""
    s = STATE["s"]
    finished = datetime.now(timezone.utc)
    with db.connect(s, autocommit=True) as c:
        m = c.execute(q("timing.model_calls_window"), {"started": started, "finished": finished}).fetchone()
        d = c.execute(q("timing.document_size"), {"doc_id": doc_id}).fetchone()
        c.execute(q("timing.insert"), {
            "run_log_id": run_id, "doc_id": doc_id, "stage": stage, "started_at": started, "finished_at": finished,
            "wall_seconds": round(wall, 2), "model_seconds": m["sec"], "n_calls": m["n"], "input_tokens": m["i"],
            "output_tokens": m["o"], "cache_read": m["cr"], "cache_write": m["cw"],
            "pages": d["page_count"] if d else None, "chunks": d["chunks"] if d else None, "model_ids": m["model_ids"],
            "status": "error" if error else "ok", "error": error})


@app.command()
def init():
    from agentee import registry

    s = STATE["s"]
    db.ensure_database(s)
    with db.connect(s) as conn:  # registry first: a refused binding stops init before anything is created
        reg = registry.register_all(conn, s)
        conn.commit()
    typer.echo(json.dumps(reg, indent=1))
    db.init_schema(s)
    if s.graph_engine == "neo4j":
        graph.init(s)
    metas = load_metadata(s)
    with db.connect(s) as conn:
        n = seed_issuers(conn, metas)
        conn.commit()
    typer.echo(f"schema '{s.schema}' ready in database '{s.raw['postgres']['database']}'; corpus '{s.corpus_name}': "
               f"{n} new issuers from {len(metas)} metadata rows")


@app.command()
def sample(budget: Optional[int] = typer.Option(None, help="chunks to pick (default: sampling.budget_chunks)"),
           subset_of: Optional[str] = typer.Option(None, help="draw only from the chunks this profile processed (Test 2)"),
           rescore: bool = typer.Option(False, help="recompute every cue score"),
           test_of: Optional[str] = typer.Option(None, help="test sample: whole documents of this profile's sample"),
           num_chunks: Optional[int] = typer.Option(None, help="with --test-of: about this many chunks"),
           extend: bool = typer.Option(False, help="with --test-of: keep the documents already in the test sample"),
           wave: Optional[int] = typer.Option(None, help="sample corpus wave N (2, 3, ...): earlier waves are kept; "
                                                          "with --test-of: add documents of that wave only"),
           rate: Optional[float] = typer.Option(None, help="with --wave: share of the wave's candidate chunks "
                                                           "(default: sampling.rate)"),
           dry_run: bool = typer.Option(False, help="with --wave: write the report only, nothing in the database")):
    from agentee import sample as sampling

    if wave is not None and not test_of:
        from agentee import sample_wave
        r = sample_wave.run(STATE["s"], wave, rate, dry_run)
        if not dry_run:
            _log("sample", r, _log("sample"))
        typer.echo(json.dumps(r, indent=1, default=str))
        return
    rid = _log("sample")
    if test_of:
        if not num_chunks:
            raise typer.BadParameter("--test-of needs --num-chunks")
        r = sampling.run_test(STATE["s"], test_of, num_chunks, extend, wave)
    else:
        r = sampling.run(STATE["s"], budget, subset_of, rescore)
    _log("sample", r, rid)
    typer.echo(json.dumps(r, indent=1, default=str))


def _docs(docs: list[str] | None) -> list:
    s = STATE["s"]
    metas = [m for m in load_metadata(s) if (s.documents_dir / f"{m.doc_id}.pdf").exists()]
    with db.connect(s, autocommit=True) as c:
        picked = {r["doc_id"]: r["wave"] for r in c.execute(q("sample.picked_documents"))}
    if picked:
        metas = [m for m in metas if m.doc_id in picked]
    if docs:
        metas = [m for m in metas if m.doc_id in set(docs)]
    return sorted(metas, key=lambda m: (picked.get(m.doc_id, 1), m.published_at, m.doc_id))   # (wave, date): A18


@app.command()
def ingest(docs: Optional[list[str]] = typer.Argument(None)):
    s = STATE["s"]
    rid = _log("ingest")
    out = []
    with db.connect(s) as conn:
        for m in _docs(docs):
            st = conn.execute(q("documents.status_get"), {"doc_id": m.doc_id}).fetchone()
            if st and st["status"] != "NEW":
                typer.echo(f"{m.doc_id}: already ingested ({st['status']})")
                continue
            t0, started = time.monotonic(), datetime.now(timezone.utc)
            try:
                r = ingest_document(conn, s, m)
                conn.commit()
            except Exception as exc:
                conn.rollback()
                _record_time(rid, m.doc_id, "INGESTED", started, time.monotonic() - t0, f"{type(exc).__name__}: {exc}"[:1000])
                raise
            r["seconds"] = round(time.monotonic() - t0, 1)
            _record_time(rid, m.doc_id, "INGESTED", started, time.monotonic() - t0)
            out.append(r)
            typer.echo(json.dumps(r))
    _log("ingest", {"documents": out}, rid)


@app.command()
def run(docs: Optional[list[str]] = typer.Argument(None),
        until: str = typer.Option("COMMITTED", help="stop after this status")):
    """Every stage at once with stage workers (agentee.pipeline): extraction ahead across documents, resolution and
    commit in date order. Resumable."""
    from agentee import pipeline
    from agentee.llm import make_llms

    s = STATE["s"]
    llms = make_llms(s)
    rid = _log("run")
    with db.connect(s, autocommit=True) as conn:
        rows = conn.execute(q("documents.list_by_date")).fetchall()
    wanted = set(docs) if docs else None
    rows = [(r["doc_id"], r["status"]) for r in rows if not wanted or r["doc_id"] in wanted]
    try:
        summary = pipeline.run(s, llms, rows, until, rid, echo=tqdm.write)
    except Exception as exc:
        _log("run", {"stopped": True, "error": str(exc)[:500]}, rid)
        raise
    _log("run", summary, rid)


@app.command()
def commit(docs: Optional[list[str]] = typer.Argument(None)):
    """Re-commit verified documents: PostgreSQL mirror, then the engine (idempotent; no model call)."""
    s = STATE["s"]
    rid = _log("commit")
    with db.connect(s, autocommit=True) as c:
        todo = [r["doc_id"] for r in c.execute(q("documents.committable"))]
    if docs:
        todo = [d for d in todo if d in set(docs)]
    out = {}
    for d in tqdm(todo, desc="commit", unit="doc", dynamic_ncols=True):
        for stage, fn in (("COMMITTED_PG", graph.commit_pg), ("COMMITTED", graph.project)):
            t0, started = time.monotonic(), datetime.now(timezone.utc)
            out[d] = fn(s, d)
            _record_time(rid, d, stage, started, time.monotonic() - t0)
            with db.connect(s, autocommit=True) as c:
                c.execute(q("documents.set_status"), {"status": stage, "doc_id": d})
    _log("commit", {"documents": len(todo)}, rid)
    typer.echo(f"{len(todo)} documents committed")


graph_app = typer.Typer(no_args_is_help=True, help="The engine's copy of the run (rebuilt from the PostgreSQL mirror).")
app.add_typer(graph_app, name="graph")


@graph_app.command("rebuild")
def graph_rebuild():
    """Empty the run's namespace in the engine and project the whole mirror again."""
    typer.echo(json.dumps(graph.rebuild(STATE["s"])))


@graph_app.command("sync")
def graph_sync():
    """Project the documents whose mirror rows the engine does not hold yet."""
    docs = graph.sync(STATE["s"])
    typer.echo(f"{len(docs)} documents projected")


@graph_app.command("prune")
def graph_prune(dry_run: bool = typer.Option(False, help="report only: write no decision, leave the engine as it is")):
    """Prune tail primitives (A19): keep a primitive when an anchor (a primitive with a mention in a core document) is
    within pruning.max_hops (agentee.yaml; "half_diameter" = half the diameter of the largest connected piece), edges
    read both ways. Recomputed from scratch; nothing is deleted from PostgreSQL; the engine is rebuilt without them."""
    s = STATE["s"]
    rid = _log("graph prune", {"dry_run": dry_run})
    r = prune.run(s, dry_run=dry_run)
    _log("graph prune", {k: r[k] for k in ("diameter", "max_hops", "anchors", "kept", "pruned", "edges_skipped")}, rid)
    typer.echo(json.dumps({k: v for k, v in r.items() if k != "examples"}, default=str))


@graph_app.command("check")
def graph_check():
    """Compare the engine with the mirror; exit code 1 when they differ."""
    r = graph.check(STATE["s"])
    typer.echo(json.dumps(r, indent=1, default=str))
    raise typer.Exit(0 if r["equal"] else 1)


wave_app = typer.Typer(no_args_is_help=True, help="Corpus waves (work plan A14-A19): metadata rows by wave.")
app.add_typer(wave_app, name="wave")


@wave_app.command("init")
def wave_init():
    """Create document_waves in the corpus database and record the rows present now as wave 1 (once)."""
    from agentee import waves
    typer.echo(json.dumps(waves.backfill_wave1(STATE["s"])))


@wave_app.command("load")
def wave_load(metadata: str = typer.Option(..., help="metadata file: CSV (';' or ',') or pg_dump of info_financiere"),
              originals: Optional[str] = typer.Option(None, help="directory holding the delivered files"),
              dry_run: bool = typer.Option(False, help="report what would happen; write and move nothing"),
              seed: bool = typer.Option(True, help="add the new issuers to this profile's registry")):
    """Load a delivery as the next wave: metadata into info_financiere (insert if absent), files into the corpus
    directory, the metadata file into metadata_dir, rows into document_waves; late files join the wave (A16)."""
    from pathlib import Path

    from agentee import waves
    r = waves.load(STATE["s"], Path(metadata), Path(originals) if originals else None, dry_run, seed)
    typer.echo(json.dumps(r, indent=1, default=str))


@wave_app.command("docling")
def wave_docling(wave: Optional[int] = typer.Option(None, help="wave number (default: the latest)"),
                 limit: Optional[int] = typer.Option(None, help="process at most this many PDFs (e.g. for timing)"),
                 retry_failed: bool = typer.Option(False, help="also retry the PDFs docling failed on before"),
                 workers: Optional[int] = typer.Option(None, help="parallel processes (default: corpora.<corpus>."
                                                                  "docling.workers, else 1)")):
    """docling on the wave's PDFs without _extracted.csv (dropped subtypes and rows without a file skipped);
    resumable: run it again to continue. The PDFs left are split over the workers by page count (--limit is per
    worker); a crashed worker is restarted. A PDF that fails with OCR on is tried again with OCR off."""
    from agentee import waves
    s = STATE["s"]
    n = workers or (s.corpus.get("docling") or {}).get("workers", 1)
    r = waves.docling_parallel(s, n, wave, limit, retry_failed, progress=lambda m: typer.echo(m))
    typer.echo(json.dumps(r, indent=1))


@wave_app.command("status")
def wave_status():
    """Rows, files and docling status per wave."""
    from agentee import waves
    typer.echo(json.dumps(waves.summary(STATE["s"]), indent=1, default=str))


@app.command()
def status():
    s = STATE["s"]
    with db.connect(s, autocommit=True) as c:
        for r in c.execute(q("status.documents")):
            typer.echo(f"{r['doc_id']:<28} {r['status']:<10} pages {r['page_count'] or 0:>3}  chunks {r['chunks']:>3}  "
                       f"mentions {r['mentions']:>4}  relations {r['relations']:>4}  accepted {r['accepted']:>4}"
                       + (f"  ERROR {r['error'][:80]}" if r["error"] else ""))
        calls = c.execute(q("status.calls_by_agent")).fetchall()
        for k in calls:
            typer.echo(f"calls {k['agent']:<10} {k['n']:>5}  in {k['i'] or 0:>9}  out {k['o'] or 0:>8}  "
                       f"cache read {k['cr'] or 0:>9}  write {k['cw'] or 0:>8}  model time {k['sec'] or 0:>6}s")
        p = c.execute(q("prune.latest")).fetchone()
        if p:
            typer.echo(f"pruning {p['run_at']:%Y-%m-%d %H:%M}  hops {p['max_hops']} ({p['max_hops_setting']}, diameter "
                       f"{p['diameter']})  anchors {p['anchors']}  kept {p['kept']}  pruned {p['pruned']}")
    try:
        typer.echo("neo4j " + json.dumps(graph.counts(s)))
    except Exception as exc:
        typer.echo(f"neo4j not reachable: {type(exc).__name__}")


if __name__ == "__main__":
    app()
