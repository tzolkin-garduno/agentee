"""Wipe ALL agentee data: every profile's schema (protected ones included), the registry schema, and every profile's
Neo4j namespace.

  PostgreSQL : drops the schemas of the profiles in the config and the registry schema (`postgres.registry_schema`).
               The database is never dropped; other schemas (Koeema's `koeema`, `public`, leftovers) are listed and
               kept (work plan A8).
  Neo4j      : deletes the nodes (and their edges) whose `ns` is a configured profile. Constraints are kept (`init`
               recreates them anyway). Nodes of other namespaces are kept.
  Kept       : the docling cache, results/, legacy/.

Without --yes, only lists what would be erased. Run through useful_tools/wipe_all.sh, which asks for a typed
confirmation. Afterwards: python -m agentee.cli --profile <p> init, for each profile.
"""
from __future__ import annotations

import argparse

from agentee import db, graph
from agentee.config import load_settings
from agentee.queries import q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    s = load_settings(_any_profile(a.config), a.config)
    runs = list(s.raw["profiles"])
    schemas = runs + [s.registry_schema]

    db.ensure_database(s)
    with db.connect(s, autocommit=True) as c:
        present = c.execute(q("wipe.schemas_present"), {"names": schemas}).fetchall()
        others = [r["schema"] for r in c.execute(q("wipe.other_schemas"), {"names": schemas})]
        print(f"PostgreSQL database '{s.raw['postgres']['database']}': schemas to drop")
        for r in present:
            print(f"  {r['schema']:<24} {r['tables']:>3} tables  {r['size']}")
        if not present:
            print("  (none)")
        print("Kept (not managed by agentee): " + (", ".join(others) or "(none)"))
        neo = s.graph_engine == "neo4j"
        if neo:
            with graph.driver(s) as d:
                by_ns = d.execute_query(q("wipe.nodes_by_run"), runs=runs).records
            print("Neo4j nodes to delete: " + (", ".join(f"{r['ns']} {r['c']}" for r in by_ns) or "(none)"))
        if not a.yes:
            print("Dry run: nothing erased.")
            return
        for r in present:
            c.execute(q("wipe.drop_schema", run=r["schema"]))
    if neo:
        with graph.driver(s) as d:
            while d.execute_query(q("wipe.delete_batch"), runs=runs).records[0]["c"]:
                pass
    print("Done. Recreate with: python -m agentee.cli --profile <profile> init")


def _any_profile(config) -> str:
    """Connections are the same for every profile; pick the first one only to read them."""
    import yaml

    from agentee.config import DEFAULT_CONFIG

    return next(iter(yaml.safe_load(open(config or DEFAULT_CONFIG, encoding="utf-8"))["profiles"]))


if __name__ == "__main__":
    main()
