"""Wave-1 invariant (corpus waves, work plan §8, step W0): earlier waves are never redone nor changed.

snapshot  records, for every table of the given profiles' schemas and for car_manufacture.info_financiere, the column
          list and one md5 per row (row text over those columns only, so columns added later are ignored), keyed by
          the primary key (by the row hash itself for a table without one); and the sha256 of every existing
          <doc_id>_extracted.csv in the corpus directory (docling output, never regenerated).
check     compares the live data with a snapshot. A row of the snapshot that is missing or changed is reported per
          table; new rows are counted (additions are allowed). Exit code 1 when a snapshot row is missing or changed
          in a table not listed with --allow-changed, or when an extracted CSV is missing or changed. --allow-rows FILE allows
          changes to the rows it lists only ({"schema.table": [primary key, ...]}; e.g. the late files' sample rows
          that sample --wave writes to results/waves/wave<N>/allowed_changes.json). A snapshot row of graph_nodes or
          graph_memberships may change when a document of a later wave touches that node (an edge or a membership from
          it): the node is projected again and its membership gains the document (W6).

  ../.venv/bin/python tests/wave_invariant.py snapshot results/waves/w0/wave1_snapshot.json.gz
  ../.venv/bin/python tests/wave_invariant.py check results/waves/w0/wave1_snapshot.json.gz [--allow-changed t1,t2] [--allow-rows F]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg import sql

from agentee import db
from agentee.config import load_settings

PROFILES = ("qwen_full", "qwen_test")


def _tables(conn, schema: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "select tablename from pg_tables where schemaname = %s order by tablename", (schema,))]


def _columns(conn, schema: str, table: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "select column_name from information_schema.columns where table_schema = %s and table_name = %s "
        "order by ordinal_position", (schema, table))]


def _pkey(conn, schema: str, table: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "select a.attname from pg_index i join pg_attribute a on a.attrelid = i.indrelid and a.attnum = any(i.indkey) "
        "where i.indrelid = %s::regclass and i.indisprimary order by array_position(i.indkey, a.attnum)",
        (f'"{schema}"."{table}"',))]


def _rows(conn, schema: str, table: str, cols: list[str], pkey: list[str]) -> dict[str, str] | list[str]:
    """{primary key text: md5 of the row over `cols`}, or the sorted list of row md5s without a primary key."""
    row = sql.SQL("md5(row({})::text)").format(sql.SQL(", ").join(sql.Identifier(c) for c in cols))
    ident = sql.Identifier(schema, table)
    if pkey:
        key = sql.SQL("row({})::text").format(sql.SQL(", ").join(sql.Identifier(c) for c in pkey))
        return {k: h for k, h in conn.execute(sql.SQL("select {}, {} from {}").format(key, row, ident))}
    return sorted(h for (h,) in conn.execute(sql.SQL("select {} from {}").format(row, ident)))


def _table_snapshot(conn, schema: str, table: str, cols: list[str] | None = None) -> dict:
    cols = cols or _columns(conn, schema, table)
    pkey = _pkey(conn, schema, table)
    return {"columns": cols, "pkey": pkey, "rows": _rows(conn, schema, table, cols, pkey)}


def _extracted_csvs(pdf_dir: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pdf_dir.glob("*_extracted.csv"))}


def _connections(s):
    return (psycopg.connect(db.server_dsn(s)),
            psycopg.connect(db.server_dsn(s, s.corpus["metadata_db"])))


def snapshot(out: Path) -> None:
    s = load_settings("qwen_full")
    snap = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "profiles": {}, "corpus": {}}
    agentee_conn, corpus_conn = _connections(s)
    with agentee_conn, corpus_conn:
        for p in PROFILES:
            snap["profiles"][p] = {t: _table_snapshot(agentee_conn, p, t) for t in _tables(agentee_conn, p)}
        snap["corpus"]["info_financiere"] = _table_snapshot(corpus_conn, "public", "info_financiere")
    snap["extracted_csv"] = _extracted_csvs(s.documents_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(snap, f)
    for p, tables in snap["profiles"].items():
        print(p, sum(len(t["rows"]) for t in tables.values()), "rows in", len(tables), "tables")
    print("info_financiere", len(snap["corpus"]["info_financiere"]["rows"]), "rows")
    print("extracted csv", len(snap["extracted_csv"]), "files")
    print("written", out, out.stat().st_size, "bytes")


def _key_text(k: str) -> str:
    """Row key as stored, "(value)", to the value (one-column primary keys)."""
    return k[1:-1].strip('"') if k.startswith("(") and k.endswith(")") else k


def _compare(old: dict, new: dict, allowed: set[str] = frozenset()) -> dict:
    if isinstance(old["rows"], dict):
        missing = sum(k not in new["rows"] for k in old["rows"])
        changed = sum(k in new["rows"] and new["rows"][k] != h and _key_text(k) not in allowed
                      for k, h in old["rows"].items())
        added = sum(k not in old["rows"] for k in new["rows"])
    else:
        o, n = Counter(old["rows"]), Counter(new["rows"])
        missing, changed, added = sum((o - n).values()), 0, sum((n - o).values())
    return {"missing": missing, "changed": changed, "added": added}


def _touched_by_later_waves(conn, schema: str) -> dict[str, set[str]]:
    """Row keys of graph_nodes and graph_memberships that documents of waves > 1 touch."""
    if "graph_nodes" not in _tables(conn, schema) or "sample_documents" not in _tables(conn, schema):
        return {}
    later = sql.SQL("(SELECT doc_id FROM {} WHERE wave > 1)").format(sql.Identifier(schema, "sample_documents"))
    nodes = {r[0] for r in conn.execute(sql.SQL(
        "SELECT DISTINCT u FROM (SELECT src_uid AS u, doc_id FROM {e} UNION ALL SELECT dst_uid, doc_id FROM {e}) x "
        "WHERE doc_id IN {later} UNION SELECT node_uid FROM {m} WHERE doc_ids && ARRAY(SELECT doc_id FROM {s} "
        "WHERE wave > 1)").format(e=sql.Identifier(schema, "graph_edges"), m=sql.Identifier(schema, "graph_memberships"),
                                   s=sql.Identifier(schema, "sample_documents"), later=later))}
    mships = {k for (k,) in conn.execute(sql.SQL("SELECT row(node_uid, domain_uid)::text FROM {} WHERE node_uid = ANY(%s)")
                                         .format(sql.Identifier(schema, "graph_memberships")), (sorted(nodes),))}
    return {f"{schema}.graph_nodes": {f"({u})" for u in nodes}, f"{schema}.graph_memberships": mships}


def check(path: Path, allow_changed: set[str], allow_rows: dict | None = None) -> int:
    allow_rows = {t: {str(k) for k in ks} for t, ks in (allow_rows or {}).items()}
    touched_keys: dict[str, set[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        snap = json.load(f)
    s = load_settings("qwen_full")
    bad = []
    agentee_conn, corpus_conn = _connections(s)
    with agentee_conn, corpus_conn:
        for p in snap["profiles"]:
            touched_keys |= _touched_by_later_waves(agentee_conn, p)
        targets = [(agentee_conn, p, t, v) for p, tables in snap["profiles"].items() for t, v in tables.items()]
        targets.append((corpus_conn, "public", "info_financiere", snap["corpus"]["info_financiere"]))
        for conn, schema, table, old in targets:
            name = f"{schema}.{table}"
            if table not in _tables(conn, schema):
                print(f"{name}: TABLE MISSING")
                bad.append(name)
                continue
            allowed = allow_rows.get(name, set()) | {_key_text(k) for k in touched_keys.get(name, set())}
            r = _compare(old, _table_snapshot(conn, schema, table, old["columns"]), allowed)
            if touched_keys.get(name):
                r["touched_by_later_waves"] = _compare(old, _table_snapshot(conn, schema, table, old["columns"]))[
                    "changed"] - r["changed"]
            flag = r["missing"] or (r["changed"] and table not in allow_changed and name not in allow_changed)
            if flag:
                bad.append(name)
            if flag or r["changed"] or r["added"] or r.get("touched_by_later_waves"):
                print(f"{name}: missing {r['missing']}, changed {r['changed']}, added {r['added']}"
                      + (f", touched by later waves {r['touched_by_later_waves']}" if r.get("touched_by_later_waves")
                         else "") + ("  <-- NOT ALLOWED" if flag else ""))
    now = _extracted_csvs(s.documents_dir)
    gone = [k for k in snap["extracted_csv"] if k not in now]
    diff = [k for k, h in snap["extracted_csv"].items() if k in now and now[k] != h]
    print(f"extracted csv: {len(snap['extracted_csv'])} in snapshot, missing {len(gone)}, changed {len(diff)}, "
          f"new {len(set(now) - set(snap['extracted_csv']))}")
    if gone or diff:
        bad.append("extracted_csv")
    print("INVARIANT HOLDS" if not bad else f"INVARIANT BROKEN: {', '.join(bad)}")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot").add_argument("path", type=Path)
    c = sub.add_parser("check")
    c.add_argument("path", type=Path)
    c.add_argument("--allow-changed", default="", help="comma-separated tables whose snapshot rows may change")
    c.add_argument("--allow-rows", type=Path, default=None, help='JSON {"schema.table": [key, ...]}: rows that may change')
    a = ap.parse_args()
    if a.cmd == "snapshot":
        snapshot(a.path)
    else:
        rows = json.loads(a.allow_rows.read_text()) if a.allow_rows else None
        sys.exit(check(a.path, {t for t in a.allow_changed.split(",") if t}, rows))


if __name__ == "__main__":
    main()
