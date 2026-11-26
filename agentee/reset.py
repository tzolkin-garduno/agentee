"""Reset a profile from a stage onward, or drop its schema. Protected profiles (opus_full) are refused.

  --from relations   : verification, relation checks and commit redone (relations back to DRAFT, graph mirror emptied)
  --from resolution  : + resolution decisions, entities created from mentions, mention aliases
  --from entities    : + extraction and triage (mentions, relation drafts, repairs, agent runs, model calls, work items)
  --from chunks      : + chunks, their sentences and docling items (chunking redone)
  --from all         : everything in the profile (issuer registry, documents and sample included), the docling cache,
                       and the run's registry entry (so its corpus, ontology, embedding or agent models may change)
  --drop-schema      : drops the profile's PostgreSQL schema itself (next `init` recreates it with the current DDL),
                       its registry entry and its Neo4j namespace

Only this profile's schema, registry entry and Neo4j namespace are touched; never the database, never another schema
(Koeema's included; work plan A8). The Neo4j graph of the profile (ns) is erased at every level. running_times is kept
at every level except --drop-schema. Without --yes, only lists what would be erased.
"""
from __future__ import annotations

import argparse
import shutil

from agentee import db, graph
from agentee.config import load_settings
from agentee.ingest import DOCLING_CACHE
from agentee.queries import q, statements
from agentee.registry import ensure_registry

LEVELS = ["relations", "resolution", "entities", "chunks", "all"]


def plan(level: str) -> list[str]:
    return LEVELS[: LEVELS.index(level) + 1]


def _graph_counts(s) -> None:
    try:
        gc = graph.counts(s)
        print(f"Neo4j namespace '{s.ns}': " + ", ".join(f"{k} {v}" for k, v in gc.items()))
    except Exception as exc:  # Neo4j down: report it, the delete below will fail loudly
        print(f"Neo4j namespace '{s.ns}': not reachable ({type(exc).__name__})")


def drop_schema(s, yes: bool) -> None:
    print(f"Profile '{s.profile}' — drop PostgreSQL schema '{s.schema}' (all its tables, running_times included), "
          f"its entry in '{s.registry_schema}', and its Neo4j namespace.")
    _graph_counts(s)
    if not yes:
        print("Dry run: nothing erased.")
        return
    with db.connect(s) as conn:
        ensure_registry(conn, s)
        conn.execute(q("registry.run_delete", registry=s.registry_schema), {"run_id": s.profile})
        conn.execute(q("run.drop_schema", run=s.schema))
        conn.commit()
    if s.graph_engine == "neo4j":
        graph.delete_namespace(s)
    print("Done. Recreate with: python -m agentee.cli --profile", s.profile, "init")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from", dest="level", choices=LEVELS)
    mode.add_argument("--drop-schema", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    s = load_settings(a.profile, a.config)
    if s.protected:
        raise SystemExit(f"Refused: profile '{s.profile}' is protected and is never reset.")
    if a.drop_schema:
        drop_schema(s, a.yes)
        return
    steps = plan(a.level)
    with db.connect(s) as conn:
        print(f"Profile '{s.profile}' — reset from '{a.level}'. PostgreSQL schema '{s.schema}':")
        for st in steps:
            for label, n in conn.execute(q(f"reset.count.{st}")).fetchone().items():
                print(f"  {label:<40} {n:>8}")
        _graph_counts(s)
        if a.level == "all":
            n = len(list(DOCLING_CACHE.glob("*.json"))) if DOCLING_CACHE.exists() else 0
            print(f"Docling cache files: {n} (shared; docling will run again)")
            print(f"Registry entry of run '{s.profile}' in '{s.registry_schema}' (re-registered at the next init)")
        kept = conn.execute(q("reset.count.running_times")).fetchone()["n"]
        print(f"  {'running_times (kept, never erased)':<40} {kept:>8}")
        if not a.yes:
            print("Dry run: nothing erased.")
            return
        with conn.transaction():
            for st in steps:
                for stmt in statements(f"reset.delete.{st}"):
                    conn.execute(stmt)
            if a.level == "all":
                ensure_registry(conn, s)
                conn.execute(q("registry.run_delete", registry=s.registry_schema), {"run_id": s.profile})
    if s.graph_engine == "neo4j":
        graph.delete_namespace(s)
    if a.level == "all" and DOCLING_CACHE.exists():
        shutil.rmtree(DOCLING_CACHE)
    print("Done.")


if __name__ == "__main__":
    main()
