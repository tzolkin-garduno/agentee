"""Generate docs/agentee_v0_2/agentee_pg_schema_v0_2.mmd from the DDL in agentee/queries.json (ddl.registry, ddl.run_schema).

Every table, column and type, primary keys, foreign keys (one relationship line each) and the allowed values of CHECK
(col IN (...)) constraints come from the DDL itself, so the diagram cannot drift from the schema. Run after any DDL change:
  ../.venv/bin/python tests/gen_schema_diagram.py
"""
from __future__ import annotations

import re
from pathlib import Path

from agentee.queries import catalog

OUT = Path(__file__).resolve().parents[2] / "docs/agentee_v0_2/agentee_pg_schema_v0_2.mmd"
TYPE = {"text[]": "text_array", "int[]": "int_array", "bigserial": "bigserial", "timestamptz": "timestamptz"}
NOTES = {   # short meanings, by table.column (shown when no CHECK list applies)
    "documents.doc_id": "PDF file name", "chunks.chunk_id": "doc_id:0007", "mentions.mention_id": "chunk_id:m3",
    "relations.relation_id": "chunk_id:r2", "relations.quote": "rebuilt from the cited sentences",
    "relations.sids": "cited sentences", "mentions.sid": "sentence of the mention",
    "entities.embedding": "dimension of the run's embedding model", "entities.scope_doc_id": "generic terms only",
    "sentences.text": "chunk text[char_start:char_end]", "model_calls.params": "effort, max_tokens, batch_size, batch_active",
    "model_calls.served_model": "name returned by the provider", "agent_runs.prompt_sha256": "of the system prompt",
    "graph_nodes.uid": "ns:entity_id (Neo4j key)", "graph_edges.uid": "ns:relation_id (Neo4j relation_id)",
    "graph_edges.date": "publication day", "graph_domains.uid": "ns:domain_id",
    "running_times.model_seconds": "summed by document and stage", "registry_models.identity_sha256":
    "a changed identity under the same id is refused", "registry_ontologies.sha256": "a changed file is refused",
    "registry_runs.run_id": "= profile = schema = Neo4j ns", "registry_runs.prompt_sha256": "per agent",
    "registry_models.settings": "serving settings (may change)", "triage_decisions.score": "P(yield)",
    "work_items.chunk_id": "EXTRACT items only", "sample_chunks.score": "cue score",
    "sample_documents.wave": "corpus wave (1 = first sample)", "sample_chunks.wave": "corpus wave",
    "corpus_document_waves.wave": "1 = rows present when the table was created",
    "corpus_document_waves.docling_version": "docling that wrote the CSV",
}


def split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def tables() -> list[tuple[str, list[dict], list[tuple]]]:
    stmts = (catalog()["ddl.registry"]["query"] + catalog()["ddl.run_schema"]["query"]
             + ["CORPUS " + st for st in catalog()["ddl.document_waves"]["query"]])
    # columns added in place (ALTER TABLE ... ADD COLUMN IF NOT EXISTS) and CHECKs added by DO blocks: folded in below
    added: dict[str, list[str]] = {}
    added_checks: dict[str, dict[str, str]] = {}
    for st in stmts:
        a = re.match(r"ALTER TABLE (\w+) ADD COLUMN IF NOT EXISTS (.*)$", st)
        if a:
            added.setdefault(a.group(1), []).append(a.group(2))
        d = re.search(r"ALTER TABLE (\w+) ADD CONSTRAINT \w+ CHECK \((\w+) IN \(([^)]*)\)\)", st)
        if d and st.startswith("DO "):
            added_checks.setdefault(d.group(1), {})[d.group(2)] = d.group(3)
    out = []
    for st in stmts:
        corpus = st.startswith("CORPUS ")
        m = re.match(r"(?:CORPUS )?CREATE TABLE IF NOT EXISTS (\{registry\}\.)?(\w+) \((.*)\)$", st)
        if not m:
            continue
        name = ("registry_" if m.group(1) else "corpus_" if corpus else "") + m.group(2)
        cols, pk, fks, checks = [], [], [], dict(added_checks.get(m.group(2), {}))
        for part in split_top(m.group(3)) + ([] if m.group(1) or corpus else added.get(m.group(2), [])):
            if part.startswith("PRIMARY KEY"):
                pk += [x.strip() for x in re.search(r"\((.*)\)", part).group(1).split(",")]
                continue
            if part.startswith(("UNIQUE", "CHECK")):
                for col, vals in re.findall(r"(\w+) IN \(([^)]*)\)", part):
                    checks[col] = vals
                continue
            cm = re.match(r"(\w+) (\S+(?:\(\d+,\d+\))?)(.*)$", part)
            col, typ, rest = cm.group(1), cm.group(2), cm.group(3)
            typ = "vector" if typ.startswith("vector") else TYPE.get(typ, re.sub(r"\(.*", "", typ))
            ref = re.search(r"REFERENCES (\{registry\}\.)?(\w+)", rest)
            if "PRIMARY KEY" in rest:
                pk.append(col)
            ck = re.search(r"CHECK \(\w+ IN \(([^)]*)\)\)", rest)
            if ck:
                checks[col] = ck.group(1)
            c = {"name": col, "type": typ, "null": "NOT NULL" not in rest and "PRIMARY KEY" not in rest}
            if ref and ref.group(2) == "info_financiere":
                c["note"] = "info_financiere.recordid (corpus table, not shown)"
            elif ref:
                parent = ("registry_" if ref.group(1) else "") + ref.group(2)
                c["fk"] = parent
                fks.append((parent, col, c["null"]))
            cols.append(c)
        for c in cols:
            c["pk"] = c["name"] in pk
            if c.get("note"):
                pass
            elif c["name"] in checks:
                c["note"] = " | ".join(v.strip().strip("'") for v in checks[c["name"]].split(","))
            elif f"{name}.{c['name']}" in NOTES:
                c["note"] = NOTES[f"{name}.{c['name']}"]
        out.append((name, cols, fks))
    return out


def render() -> str:
    ts = tables()
    L = ["%% agentee PostgreSQL schema v0.2 (built 2026-11-20), GENERATED from agentee/agentee/queries.json "
         "(ddl.registry, ddl.run_schema, ddl.document_waves)",
         "%% by agentee/tests/gen_schema_diagram.py; do not edit by hand. Database `agentee`. Tables prefixed registry_ "
         "live in schema",
         "%% agentee_registry (shared by all runs); the others in the run's own schema (= profile = Neo4j ns). Schema "
         "koeema (Koeema's) is",
         "%% not shown. corpus_document_waves lives in the corpus database (car_manufacture), beside info_financiere "
         "(corpus waves, A14);",
         "%% Arrays: text_array, int_array. Comments: allowed values (CHECK) or meaning. Relationship labels: "
         "the foreign-key column.",
         "erDiagram"]
    for name, cols, _ in ts:
        L.append(f"    {name} {{")
        for c in cols:
            key = "PK,FK" if c["pk"] and c.get("fk") else "PK" if c["pk"] else "FK" if c.get("fk") else ""
            note = f' "{c["note"]}"' if c.get("note") else ""
            L.append(f"        {c['type']} {c['name']}{(' ' + key) if key else ''}{note}")
        L.append("    }")
    for name, _, fks in ts:
        for parent, col, nullable in fks:
            L.append(f"    {name} }}o--{'o|' if nullable else '||'} {parent} : \"{col}\"")
    return "\n".join(L) + "\n"


def main() -> None:
    OUT.write_text(render(), encoding="utf-8")
    print(f"{OUT.name}: {len(tables())} tables, {sum(len(f) for _, _, f in tables())} relationships")


if __name__ == "__main__":
    main()
