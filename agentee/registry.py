"""Model, ontology and run registry (work plan A2, A3, A10), schema `postgres.registry_schema` (agentee_registry).

Shared by every run. `init` registers the profile's models, its ontology and the run itself:
- a model id is bound forever to its identity (role, provider, family, repo or API model, quantization, dimension,
  and the Hugging Face revision for local models); a changed identity under the same id is refused;
- an ontology id is bound to the sha256 of its file; a changed file under the same id is refused;
- a run is bound to its corpus, ontology, embedding model and agent-model assignment; changing any is refused
  (another assignment is another profile, or the run is reset first).
Serving settings (host, port, max_tokens, concurrency, batch_size) may change under the same model id.
"""
from __future__ import annotations

import importlib.metadata
from pathlib import Path

from psycopg.types.json import Jsonb

from agentee.config import AGENTS, MODEL_IDENTITY, Settings, identity_sha256, model_identity
from agentee.queries import q, statements


class RegistryError(SystemExit):
    """A registration would change something the registry binds for good; the message says what."""


def _rq(s: Settings, qid: str):
    return q(qid, registry=s.registry_schema)


def local_revision(repo: str) -> str | None:
    """Commit sha of the cached Hugging Face snapshot of `repo` (refs/main), or None when not cached."""
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    ref = folder / "refs" / "main"
    if ref.is_file():
        return ref.read_text().strip() or None
    snaps = sorted((folder / "snapshots").glob("*")) if (folder / "snapshots").is_dir() else []
    return snaps[0].name if len(snaps) == 1 else None


def ensure_registry(conn, s: Settings) -> None:
    for st in statements("ddl.registry", registry=s.registry_schema):
        conn.execute(st)


def register_model(conn, s: Settings, model_id: str) -> dict:
    m = s.model(model_id)
    revision = local_revision(m["repo"]) if m.get("repo") else None
    identity = {**model_identity(m), "revision": revision}
    sha = identity_sha256(identity)
    settings = {k: v for k, v in m.items() if k not in (*MODEL_IDENTITY, "model_id")}
    row = conn.execute(_rq(s, "registry.model_get"), {"model_id": model_id}).fetchone()
    if row is None:
        conn.execute(_rq(s, "registry.model_insert"), {
            "model_id": model_id, "role": m["role"], "provider": m["provider"], "family": m["family"],
            "repo": m.get("repo"), "api_model": m.get("api_model"), "revision": revision,
            "quantization": m.get("quantization"), "dimension": m.get("dimension"),
            "identity": Jsonb(identity), "identity_sha256": sha, "settings": Jsonb(settings)})
        return {"model_id": model_id, "status": "registered", "revision": revision}
    if row["identity_sha256"] != sha:
        changed = sorted(k for k in identity if row["identity"].get(k) != identity[k])
        raise RegistryError(f"model {model_id!r} is registered with another identity (changed: {', '.join(changed)}). "
                            f"A different model needs a new id in the config.")
    if row["settings"] != settings:
        conn.execute(_rq(s, "registry.model_update_settings"), {"model_id": model_id, "settings": Jsonb(settings)})
        return {"model_id": model_id, "status": "settings updated", "revision": revision}
    return {"model_id": model_id, "status": "unchanged", "revision": revision}


def register_ontology(conn, s: Settings) -> dict:
    o = s.ontology
    row = conn.execute(_rq(s, "registry.ontology_get"), {"ontology_id": o["ontology_id"]}).fetchone()
    if row is None:
        conn.execute(_rq(s, "registry.ontology_insert"), {
            "ontology_id": o["ontology_id"], "version": str(o.get("version")) if o.get("version") else None,
            "file_name": s.ontology_path.name, "sha256": s.ontology_sha256})
        return {"ontology_id": o["ontology_id"], "status": "registered"}
    if row["sha256"] != s.ontology_sha256:
        raise RegistryError(f"ontology {o['ontology_id']!r} is registered with another file content "
                            f"({row['file_name']}, sha256 {row['sha256'][:12]}…). A changed ontology needs a new id.")
    return {"ontology_id": o["ontology_id"], "status": "unchanged"}


def code_version() -> str:
    try:
        return f"agentee {importlib.metadata.version('agentee')}"
    except importlib.metadata.PackageNotFoundError:
        return "agentee (not installed)"


def config_snapshot(s: Settings) -> dict:
    p = s.profile_cfg
    models = {p["embedding"], *(s.agent_cfg(a)["model"] for a in AGENTS)}
    return {"profile": {s.profile: p}, "agents": {a: s.agent_cfg(a) for a in AGENTS},
            "models": {mid: s.raw["models"][mid] for mid in sorted(models)},
            "ontology": s.ontology, "corpus": s.corpus, "harness": s.harness_cfg}


def register_run(conn, s: Settings) -> dict:
    """Register the profile's run; refuse any change of what a run is bound to."""
    agents = {a: s.agent_cfg(a)["model"] for a in AGENTS}
    want = {"corpus": s.corpus_name, "ontology_id": s.ontology_id, "embedding_model_id": s.embedding_model["model_id"]}
    row = conn.execute(_rq(s, "registry.run_get"), {"run_id": s.profile}).fetchone()
    snap = {"run_id": s.profile, "code_version": code_version(), "config_snapshot": Jsonb(config_snapshot(s))}
    if row is None:
        conn.execute(_rq(s, "registry.run_insert"), {**want, **snap})
        status = "registered"
    else:
        diffs = [f"{k}: {row[k]} → {v}" for k, v in want.items() if row[k] != v]
        diffs += [f"{a} model: {row['agent_models'].get(a)} → {m}" for a, m in agents.items()
                  if row["agent_models"].get(a) not in (None, m)]
        if diffs:
            raise RegistryError(f"run {s.profile!r} is registered with other bindings ({'; '.join(diffs)}). "
                                f"Use another profile, or reset this run first.")
        conn.execute(_rq(s, "registry.run_touch"), snap)
        status = "unchanged"
    for a, mid in agents.items():
        settings = {k: v for k, v in s.agent_cfg(a).items() if k != "model"}
        conn.execute(_rq(s, "registry.run_agent_insert"),
                     {"run_id": s.profile, "agent": a, "model_id": mid, "settings": Jsonb(settings)})
    return {"run_id": s.profile, "status": status, **want, "agents": agents}


def register_all(conn, s: Settings) -> dict:
    """Everything `init` registers for the profile, in one transaction (the caller commits)."""
    ensure_registry(conn, s)
    model_ids = sorted({s.embedding_model["model_id"], *(s.agent_cfg(a)["model"] for a in AGENTS)})
    return {"models": [register_model(conn, s, m) for m in model_ids],
            "ontology": register_ontology(conn, s),
            "run": register_run(conn, s)}
