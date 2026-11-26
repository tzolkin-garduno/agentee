"""The query catalogue `queries.json` (work plan A5): every PostgreSQL and Cypher query of agentee, called by id.

    q("registry.model_get", registry="agentee_registry")  -> psycopg.sql.Composed (PostgreSQL) or str (Cypher)
    statements("ddl.registry", registry=...)               -> list of statements, for DDL entries

Schema placeholders ({registry}, {run}, {source}, {database}) are filled with quoted identifiers, never by string formatting of values.
Values are always passed as query parameters.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from psycopg import sql

CATALOG = Path(__file__).with_name("queries.json")
SCHEMA_SLOTS = ("registry", "run", "source", "database")
INT_SLOTS = ("dim",)
_SLOT_RE = re.compile(r"\{(\w+)\}")


class QueryCatalogError(KeyError):
    pass


@lru_cache(maxsize=1)
def catalog() -> dict[str, dict]:
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for e in data["queries"]:
        if e["id"] in out:
            raise QueryCatalogError(f"duplicate query id {e['id']!r}")
        out[e["id"]] = e
    return out


def entry(qid: str) -> dict:
    try:
        return catalog()[qid]
    except KeyError:
        raise QueryCatalogError(f"unknown query id {qid!r}") from None


def _compose(text: str, schemas: dict[str, str]):
    """Fill {registry}/{run}/{source}/{database} with identifiers and {dim} with a positive integer (the vector
    dimension of the run's embedding model); other braces (JSON literals such as '{}') stay as they are."""
    parts, last = [], 0
    for m in _SLOT_RE.finditer(text):
        slot = m.group(1)
        if slot not in SCHEMA_SLOTS + INT_SLOTS:
            continue
        if slot not in schemas:
            raise QueryCatalogError(f"slot {{{slot}}} not given")
        if slot in INT_SLOTS:
            v = schemas[slot]
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise QueryCatalogError(f"slot {{{slot}}} must be a positive integer, got {v!r}")
            filled = sql.SQL(str(v))
        else:
            filled = sql.Identifier(schemas[slot])
        parts += [sql.SQL(text[last:m.start()]), filled]
        last = m.end()
    parts.append(sql.SQL(text[last:]))
    return sql.Composed(parts)


def q(qid: str, **schemas: str):
    e = entry(qid)
    if isinstance(e["query"], list):
        raise QueryCatalogError(f"{qid} is a list of statements: use statements()")
    return _compose(e["query"], schemas) if e["language"] == "postgresql" else e["query"]


def statements(qid: str, **schemas: str) -> list:
    e = entry(qid)
    texts = e["query"] if isinstance(e["query"], list) else [e["query"]]
    return [_compose(t, schemas) if e["language"] == "postgresql" else t for t in texts]
