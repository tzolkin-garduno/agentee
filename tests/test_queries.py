"""Step 2 of the v0.2 work plan: the query catalogue `agentee/queries.json` (work plan A5, R3).

- every id the code uses exists, and every entry is used;
- the placeholders of each query are exactly its documented params;
- no Python file outside agentee/queries.py holds SQL or Cypher text, and the shell scripts call queries by id;
- live (skipped without EE_PG_DSN): every query is planned with EXPLAIN on PostgreSQL or Neo4j; nothing is executed.
"""
from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

import pytest

from agentee import queries
from agentee.queries import catalog, q, statements
from agentee.reset import LEVELS

PKG = Path(queries.__file__).parent
ROOT = PKG.parent.parent
SOURCES = sorted(p for p in PKG.glob("*.py") if p.name != "queries.py")
# The run scripts are personal and live outside this repository (Agentic_Code_EE/useful_tools/). They are checked when
# present; the ids only they use are listed here, so the catalogue test also passes in a clone without them.
SCRIPTS = sorted((ROOT / "useful_tools").glob("*.sh"))
SCRIPT_ONLY = {"sample.picked_count"}
USE_RE = re.compile(r"""\b(?:q|statements|_rq)\((?:\s*s\s*,)?\s*f?["']([\w.{}]+)["']""")
QUERY_TEXT = re.compile(
    r"\b(SELECT\s+[\w*(]|INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+(TABLE|INDEX|UNIQUE|SCHEMA|DATABASE|"
    r"EXTENSION|CONSTRAINT|VIEW|OR\s+REPLACE)|DROP\s+(TABLE|SCHEMA|DATABASE|CONSTRAINT|INDEX)|MATCH\s*\(|MERGE\s*\(|"
    r"DETACH\s+DELETE|SET\s+search_path|SHOW\s+(CONSTRAINTS|INDEXES))")
TEST_ONLY = {"registry.drop"}


def used_ids() -> set[str]:
    out = set(SCRIPT_ONLY)
    for p in SOURCES + SCRIPTS:
        for qid in USE_RE.findall(p.read_text(encoding="utf-8")):
            if "{st}" in qid:                            # reset.count.{st}, reset.delete.{st}
                out |= {qid.replace("{st}", lv) for lv in LEVELS}
            else:
                out.add(qid)
    return out


def test_catalogue_entries_are_complete():
    for qid, e in catalog().items():
        assert e["language"] in ("postgresql", "cypher"), qid
        assert {"id", "version", "query", "params", "returns", "called_by", "description"} <= set(e), qid
        assert e["description"] and e["called_by"], qid


def test_every_used_id_exists_and_every_entry_is_used():
    used, known = used_ids(), set(catalog())
    assert not used - known, f"ids used but not in queries.json: {sorted(used - known)}"
    unused = known - used - TEST_ONLY
    assert not unused, f"entries never used: {sorted(unused)}"


@pytest.mark.parametrize("qid", sorted(catalog()))
def test_placeholders_match_params(qid):
    e = catalog()[qid]
    text = " ".join(e["query"]) if isinstance(e["query"], list) else e["query"]
    if e["language"] == "postgresql":
        found = set(re.findall(r"%\((\w+)\)s", text))
        assert not re.search(r"(?<!%)%s", text), f"{qid}: positional %s placeholder"
    else:
        found = set(re.findall(r"\$\(?\$?(\w+)", text.replace("$(", "")))
    assert found == set(e["params"]), f"{qid}: placeholders {sorted(found)} != params {sorted(e['params'])}"


def _strings(path: Path):
    toks = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
    for t in toks:
        if t.type == tokenize.STRING or t.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            yield t.start[0], t.string


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_query_text_in_python(path):
    hits = [(ln, s[:80]) for ln, s in _strings(path) if QUERY_TEXT.search(s)]
    assert not hits, f"{path.name}: query text outside queries.json: {hits}"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_query_text_in_scripts(path):
    hits = [ln for ln in path.read_text(encoding="utf-8").splitlines()
            if QUERY_TEXT.search(ln) and not ln.lstrip().startswith("#")]
    assert not hits, f"{path.name}: {hits}"


def test_schema_slots_are_identifiers():
    text = q("sample.source_picked", source='we"ird').as_string(None)
    assert '"we""ird".sample_chunks' in text                     # quoted, never pasted raw
    with pytest.raises(queries.QueryCatalogError):
        q("ddl.run_schema", run="x")                               # list entries go through statements()
    with pytest.raises(queries.QueryCatalogError):
        q("sample.source_picked")                                   # missing schema
    assert len(statements("ddl.run_schema", run="x", registry="g", dim=8)) > 30


# ---------------------------------------------------------------- live: plan every query, execute nothing
SKIP_PLAN = {"server.create_database", "run.drop_schema", "wipe.drop_schema", "session.search_path",
             "waves.drop_restore_database",                          # DDL; the metadata.stage_* queries need the
             "metadata.stage_create", "metadata.stage_copy", "metadata.stage_counts",  # temp table: run for real in
             "metadata.stage_conflicts", "metadata.stage_overlap", "metadata.stage_new",  # tests/test_waves.py
             "metadata.stage_insert", "metadata.stage_files",
             "graph.constraint_primitive", "graph.constraint_domain"}  # DDL / SET: not plannable with EXPLAIN


def _pg_entries():
    return sorted(k for k, e in catalog().items() if e["language"] == "postgresql"
                  and not k.startswith(("ddl.", "registry.")) and k not in SKIP_PLAN)


@pytest.fixture(scope="module")
def plan_run(tmp_path_factory):
    """One throwaway v0.2 run for the whole module (the per-test fixture is function-scoped)."""
    import uuid

    from agentee import db, registry
    from agentee.config import load_settings
    from conftest import write_config
    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    name = f"zz_{uuid.uuid4().hex[:8]}"
    s = load_settings(name, write_config(tmp_path_factory.mktemp("cfg"), add_profile=name, registry=f"{name}_registry"))
    with db.connect(s) as c:
        registry.register_all(c, s)
        c.commit()
    db.init_schema(s)
    yield s
    with db.connect(s, autocommit=True) as c:
        c.execute(q("run.drop_schema", run=name))
        c.execute(q("registry.drop", registry=s.registry_schema))


@pytest.mark.parametrize("qid", _pg_entries())
def test_postgresql_query_plans(plan_run, qid):
    import psycopg
    from psycopg import sql as psql

    from agentee import db
    s = plan_run
    e = catalog()[qid]
    dbname = s.corpus["metadata_db"] if qid.startswith("metadata.") else None
    conn = psycopg.connect(db.server_dsn(s, dbname)) if dbname else db.connect(s)
    with conn:
        slots = {"source": s.schema}
        texts = statements(qid, **slots) if isinstance(e["query"], list) else [q(qid, **slots)]
        params = {k: None for k in e["params"]}
        with conn.transaction(force_rollback=True):
            for t in texts:
                conn.execute(psql.SQL("EXPLAIN ") + t, params or None)


def test_registry_and_ddl_statements_compose_with_slots():
    ddl = [st.as_string(None) for st in statements("ddl.run_schema", run="r", registry="g", dim=1024)]
    assert any("vector(1024)" in x for x in ddl) and any('"g".models' in x for x in ddl)
    with pytest.raises(queries.QueryCatalogError, match="positive integer"):
        statements("ddl.run_schema", run="r", registry="g", dim="1024; DROP")


@pytest.mark.parametrize("qid", sorted(k for k, e in catalog().items() if e["language"] == "cypher" and k not in SKIP_PLAN))
def test_cypher_query_plans(plan_run, qid):
    from agentee import graph
    e = catalog()[qid]
    params = {k: ([] if k in ("labels", "uids", "chunks", "qhs", "runs", "rows") else "CONTROLS" if k == "type" else "x")
              for k in e["params"]}
    with graph.driver(plan_run) as d:
        d.execute_query("EXPLAIN " + q(qid), params)


def test_schema_diagram_matches_the_ddl():
    """docs/agentee_v0_2/agentee_pg_schema_v0_2.mmd is generated from the DDL; regenerate it after a DDL change:
    ../.venv/bin/python tests/gen_schema_diagram.py"""
    import gen_schema_diagram as g
    assert g.OUT.read_text(encoding="utf-8") == g.render(), "schema diagram out of date: run tests/gen_schema_diagram.py"
