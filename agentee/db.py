"""PostgreSQL: one database (`postgres.database`), one schema per profile. Everything operational lives here.

The DDL and every query are in `queries.json` (ddl.extensions, ddl.run_schema, server.*, session.*)."""
from __future__ import annotations

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row

from agentee.config import Settings
from agentee.queries import q, statements


def server_dsn(s: Settings, dbname: str | None = None) -> str:
    dsn = s.secret("EE_PG_DSN")
    if not dsn:
        raise SystemExit("EE_PG_DSN is not set in the env file")
    return make_conninfo(dsn, dbname=dbname or s.raw["postgres"]["database"])


def ensure_database(s: Settings) -> None:
    name = s.raw["postgres"]["database"]
    with psycopg.connect(server_dsn(s, "postgres"), autocommit=True) as c:
        if not c.execute(q("server.database_exists"), {"name": name}).fetchone():
            c.execute(q("server.create_database", database=name))


def connect(s: Settings, autocommit: bool = False) -> psycopg.Connection:
    conn = psycopg.connect(server_dsn(s), autocommit=autocommit, row_factory=dict_row)
    conn.execute(q("session.search_path", run=s.schema))
    try:
        from pgvector.psycopg import register_vector
        register_vector(conn)
    except psycopg.ProgrammingError:  # vector extension not created yet (before init)
        pass
    return conn


def init_schema(s: Settings) -> None:
    ensure_database(s)
    with psycopg.connect(server_dsn(s), autocommit=True) as c:
        has = lambda t: c.execute(q("server.relation_exists"), {"name": f'"{s.schema}".{t}'}).fetchone()[0]
        if has("documents") and not has("graph_edges"):
            raise SystemExit(f"schema '{s.schema}' has the v0.1 layout; its data is in the v0.1 export. Drop it first: "
                             f"python -m agentee.reset --profile {s.profile} --drop-schema --yes")
        run_ddl = statements("ddl.run_schema", run=s.schema, registry=s.registry_schema,
                             dim=s.embedding_model["dimension"])
        for st in statements("ddl.extensions") + run_ddl:
            c.execute(st)
