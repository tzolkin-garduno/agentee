"""Shared fixtures: throwaway profiles with their own schema, registry schema and Neo4j namespace."""
from __future__ import annotations

import uuid
from pathlib import Path

import pytest
import yaml

from agentee.config import DEFAULT_CONFIG, load_settings


def write_config(tmp_path: Path, mutate=None, add_profile: str | None = None, registry: str | None = None) -> Path:
    """A copy of agentee.yaml with absolute paths; optionally a new profile copied from qwen_test."""
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    base = DEFAULT_CONFIG.parent
    raw["env_file"] = str((base / raw["env_file"]).resolve())
    for o in raw["ontologies"].values():
        o["path"] = str((base / o["path"]).resolve())
    for c in raw["corpora"].values():
        c["pdf_dir"] = str((base / c["pdf_dir"]).resolve())
    if registry:
        raw["postgres"]["registry_schema"] = registry
    if add_profile:
        raw["profiles"][add_profile] = dict(raw["profiles"]["qwen_test"])
    if mutate:
        mutate(raw)
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "agentee.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


@pytest.fixture
def temp_run(tmp_path):
    """A registered, initialised throwaway run `zz_<hex>` (v0.2 schema, own registry); dropped afterwards."""
    from agentee import db, graph, registry
    from agentee.queries import q

    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    name = f"zz_{uuid.uuid4().hex[:8]}"
    s = load_settings(name, write_config(tmp_path, add_profile=name, registry=f"{name}_registry"))
    db.ensure_database(s)
    with db.connect(s) as c:
        registry.register_all(c, s)
        c.commit()
    db.init_schema(s)
    yield s
    try:
        graph.delete_namespace(s)
    finally:
        with db.connect(s, autocommit=True) as c:
            c.execute(q("run.drop_schema", run=name))
            c.execute(q("registry.drop", registry=s.registry_schema))
