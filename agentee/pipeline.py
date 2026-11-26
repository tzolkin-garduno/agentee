"""Stage workers (work plan §4.8, C6 and C12): `cli run` drives every stage at once, coordinated through PostgreSQL.

  extraction   `concurrency` workers claim EXTRACT work items (one per selected chunk) from work_items with
               FOR UPDATE SKIP LOCKED, oldest document first, so a batched model server stays full. A document is
               EXTRACTED when its last chunk is done.
  resolution   one thread, documents strictly in date order (the entity registry grows deterministically); each
               starts as soon as it is extracted and every earlier document is resolved.
  verification VERIFY_WORKERS threads take resolved documents in any order (the verifier batches inside a document).
  commit       one thread, documents in date order: PostgreSQL mirror, then the graph engine.

Triage (profile `triage.enabled`, off by default): before extraction, the chunks it skips are marked SKIPPED and never
queued (agentee.triage).

Every agent run and model call is tagged with its document, stage and work item (agentee.work); running_times is
then filled per document and stage from those tags and from the work items' own times, not from a time window
(stages overlap). Resumable: a killed run leaves EXTRACT items RUNNING, which go back to the queue; document-level
stages restart from the document status, and every stage is idempotent.
"""
from __future__ import annotations

import queue
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from agentee import db, graph, resolve, verify
from agentee.extract import Extractor, load_document
from agentee.queries import q
from agentee.work import doing

ORDER = ["NEW", "INGESTED", "EXTRACTED", "RESOLVED", "VERIFIED", "COMMITTED_PG", "COMMITTED"]
WORK_STAGE = {"EXTRACTED": "EXTRACT", "RESOLVED": "RESOLVE", "VERIFIED": "VERIFY", "COMMITTED": "COMMIT"}
VERIFY_WORKERS = 2


def rank(status: str) -> int:
    return ORDER.index(status) if status in ORDER else -1


def record_time(s, run_log_id: int, doc_id: str, status: str, since: datetime, error: str | None = None) -> None:
    """One running_times row for a document and stage of this run: model time and tokens of the calls tagged with
    them; wall = summed duration of the stage's work items (parallel chunks add up)."""
    stage = WORK_STAGE[status]
    with db.connect(s, autocommit=True) as c:
        m = c.execute(q("timing.stage_of_document"), {"doc_id": doc_id, "stage": stage, "since": since}).fetchone()
        w = c.execute(q("timing.work_of_document"), {"doc_id": doc_id, "stage": stage, "since": since}).fetchone()
        d = c.execute(q("timing.document_size"), {"doc_id": doc_id}).fetchone()
        now = datetime.now(timezone.utc)
        c.execute(q("timing.insert"), {
            "run_log_id": run_log_id, "doc_id": doc_id, "stage": status, "started_at": w["started"] or now,
            "finished_at": w["finished"] or now, "wall_seconds": round(float(w["busy"]), 2), "model_seconds": m["sec"],
            "n_calls": m["n"], "input_tokens": m["i"], "output_tokens": m["o"], "cache_read": m["cr"],
            "cache_write": m["cw"], "pages": d["page_count"] if d else None, "chunks": d["chunks"] if d else None,
            "model_ids": m["model_ids"], "status": "error" if error else "ok", "error": error})


def register_prompts(s) -> dict:
    """sha256 of every agent's system prompt (as the harness builds it), recorded in the run's registry entry."""
    import hashlib

    from psycopg.types.json import Jsonb

    from agentee.agent import system_prompt
    from agentee.extract import make_specs
    main, patch = make_specs(s)
    specs = {"extractor": main, "extractor_patch": patch, "resolver": resolve.make_spec(s, None),
             "verifier": verify.make_spec(s, None)}
    prompts = {k: hashlib.sha256(system_prompt(v).encode()).hexdigest() for k, v in specs.items()}
    with db.connect(s, autocommit=True) as c:
        c.execute(q("registry.run_set_prompts", registry=s.registry_schema), {"run_id": s.profile, "prompts": Jsonb(prompts)})
    return prompts


def run(s, llms: dict, docs: list[tuple[str, str]], until: str, run_log_id: int,
        echo: Callable[[str], None] = print) -> dict:
    """Run every stage up to `until` for `docs` [(doc_id, status)] given in date order. Returns per-document
    summaries; raises the first error after every worker has stopped (the run is resumable)."""
    since = datetime.now(timezone.utc)
    register_prompts(s)
    docs = [(d, st) for d, st in docs if rank(st) >= rank("INGESTED")]      # not ingested (or failed): not run
    order = [d for d, _ in docs]
    status = dict(docs)
    summary: dict[str, dict] = {d: {} for d in order}
    cond = threading.Condition()
    errors: list[BaseException] = []
    stop = threading.Event()
    limit = rank(until)

    def advance(doc_id: str, new: str, result: dict | None = None) -> None:
        with db.connect(s, autocommit=True) as c:
            c.execute(q("documents.set_status"), {"status": new, "doc_id": doc_id})
        with cond:
            status[doc_id] = new
            if result is not None:
                summary[doc_id][new] = result
            cond.notify_all()

    def fail(exc: BaseException, doc_id: str | None, stage: str) -> None:
        if doc_id:
            with db.connect(s, autocommit=True) as c:
                c.execute(q("documents.set_error"), {"error": f"{stage}: {type(exc).__name__}: {exc}"[:1000],
                                                     "doc_id": doc_id})
        with cond:
            errors.append(exc)
            stop.set()
            cond.notify_all()

    def wait_for(doc_id: str, needed: str) -> bool:
        """Block until the document reaches `needed` (True) or the run stops (False)."""
        with cond:
            cond.wait_for(lambda: stop.is_set() or rank(status[doc_id]) >= rank(needed))
            return not stop.is_set()

    def item(stage: str, doc_id: str) -> int:
        with db.connect(s, autocommit=True) as c:
            return c.execute(q("work.start"), {"stage": stage, "doc_id": doc_id}).fetchone()["work_item_id"]

    def finish(wid: int, error: str | None = None) -> None:
        with db.connect(s, autocommit=True) as c:
            c.execute(q("work.finish"), {"work_item_id": wid, "status": "FAILED" if error else "DONE", "error": error})

    # ---------------------------------------------------------------- extraction queue
    to_extract = [d for d in order if status[d] == "INGESTED"] if limit >= rank("EXTRACTED") else []
    remaining: dict[str, int] = {}
    if to_extract and (s.profile_cfg.get("triage") or {}).get("enabled"):
        from agentee import triage                           # work plan C7: off unless the profile turns it on
        echo(f"triage: {triage.decide(s, to_extract)}")
    if to_extract:
        with db.connect(s, autocommit=True) as c:
            c.execute(q("work.reset_running"))
            c.execute(q("work.abandon_running"))
            c.execute(q("trace.abandon_running"))
            c.execute(q("work.enqueue_extract"), {"doc_ids": to_extract})
            remaining = {r["doc_id"]: r["n"] for r in c.execute(q("work.pending_chunks"), {"doc_ids": to_extract})}
        for d in to_extract:
            if not remaining.get(d):
                advance(d, "EXTRACTED", {"chunks": 0})
    ex = Extractor(s, llms["extractor"]) if remaining else None
    loaded: dict[str, tuple] = {}
    load_lock = threading.Lock()

    def extraction_worker() -> None:
        while not stop.is_set():
            with db.connect(s, autocommit=True) as c:
                row = c.execute(q("work.claim_extract"), {"doc_ids": to_extract}).fetchone()
            if row is None:
                return
            d, cid, wid = row["doc_id"], row["chunk_id"], row["work_item_id"]
            try:
                with load_lock:
                    if d not in loaded:
                        with db.connect(s) as c:
                            loaded[d] = load_document(c, d)
                doc, by_seq, sents = loaded[d]
                chunk = next(x for x in by_seq.values() if x["chunk_id"] == cid)
                with doing(d, "EXTRACT", wid):
                    r = ex.chunk(doc, by_seq, sents, chunk)
                finish(wid)
            except BaseException as exc:                     # noqa: BLE001 (any failure stops the run cleanly)
                finish(wid, f"{type(exc).__name__}: {exc}"[:1000])
                fail(exc, d, "EXTRACTED")
                return
            with cond:
                acc = summary[d].setdefault("EXTRACTED", {})
                for k, v in r.items():
                    acc[k] = acc.get(k, 0) + v
                acc["chunks"] = acc.get("chunks", 0) + 1
                remaining[d] -= 1
                last = remaining[d] == 0
            if last:
                record_time(s, run_log_id, d, "EXTRACTED", since)
                advance(d, "EXTRACTED")
                echo(f"{d} EXTRACTED: {summary[d]['EXTRACTED']}")

    # ---------------------------------------------------------------- resolution, date order
    to_verify: "queue.Queue[str | None]" = queue.Queue()

    def resolver() -> None:
        try:
            for d in order:
                if limit < rank("RESOLVED") or not wait_for(d, "EXTRACTED"):
                    break
                if status[d] == "EXTRACTED":
                    wid = item("RESOLVE", d)
                    try:
                        with doing(d, "RESOLVE", wid):
                            r = resolve.run_document(s, llms["resolver"], d)
                    except BaseException as exc:             # noqa: BLE001
                        finish(wid, f"{type(exc).__name__}: {exc}"[:1000])
                        fail(exc, d, "RESOLVED")
                        return
                    finish(wid)
                    record_time(s, run_log_id, d, "RESOLVED", since)
                    advance(d, "RESOLVED", r)
                    echo(f"{d} RESOLVED: {r}")
                if status[d] == "RESOLVED":
                    to_verify.put(d)
        finally:
            for _ in range(VERIFY_WORKERS):
                to_verify.put(None)

    def verifier() -> None:
        while not stop.is_set():
            d = to_verify.get()
            if d is None or limit < rank("VERIFIED"):
                return
            wid = item("VERIFY", d)
            try:
                with doing(d, "VERIFY", wid):
                    r = verify.run_document(s, llms["verifier"], d)
            except BaseException as exc:                     # noqa: BLE001
                finish(wid, f"{type(exc).__name__}: {exc}"[:1000])
                fail(exc, d, "VERIFIED")
                return
            finish(wid)
            record_time(s, run_log_id, d, "VERIFIED", since)
            advance(d, "VERIFIED", r)
            echo(f"{d} VERIFIED: {r}")

    # ---------------------------------------------------------------- commit, date order
    def committer() -> None:
        for d in order:
            if limit < rank("COMMITTED_PG") or not wait_for(d, "VERIFIED"):
                return
            if status[d] == "COMMITTED":
                continue
            wid = item("COMMIT", d)
            try:
                with doing(d, "COMMIT", wid):
                    if status[d] == "VERIFIED":
                        advance(d, "COMMITTED_PG", graph.commit_pg(s, d))
                    if limit >= rank("COMMITTED"):
                        advance(d, "COMMITTED", graph.project(s, d))
            except BaseException as exc:                     # noqa: BLE001
                finish(wid, f"{type(exc).__name__}: {exc}"[:1000])
                fail(exc, d, "COMMITTED")
                return
            finish(wid)
            if limit >= rank("COMMITTED"):
                record_time(s, run_log_id, d, "COMMITTED", since)
            echo(f"{d} {status[d]}: {summary[d].get('COMMITTED_PG')}")

    n_ext = max(1, getattr(llms["extractor"], "concurrency", 1)) if remaining else 0
    threads = ([threading.Thread(target=extraction_worker, name=f"extract-{i}") for i in range(n_ext)]
               + [threading.Thread(target=resolver, name="resolve")]
               + [threading.Thread(target=verifier, name=f"verify-{i}") for i in range(VERIFY_WORKERS)]
               + [threading.Thread(target=committer, name="commit")])
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    echo(f"run: {round(time.monotonic() - t0, 1)} s")
    return summary
