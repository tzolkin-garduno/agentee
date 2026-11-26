"""Run configuration (v0.2): `agentee/agentee.yaml` plus connections and secrets from the env file (never printed).

The file is validated when loaded: every profile must name a known corpus, ontology and embedding model, and assign a
generative model to each agent. An invalid file stops with a ConfigError that says what is wrong.

Koeema reads this module (`DEFAULT_CONFIG`, `load_settings`, `Settings.raw["profiles"]`, `raw["postgres"]["database"]`,
`Settings.secret`): keep those names (docs/koeema_agentee_dependencies.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import yaml
from dotenv import dotenv_values

PIPELINE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PIPELINE_DIR / "agentee.yaml"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")      # profile, model and ontology ids (schema-safe)
AGENTS = ("extractor", "resolver", "verifier")
ROLES = ("generative", "embedding")
PROVIDERS = {"generative": {"local_mlx", "anthropic", "openai", "google", "hf_server"},
             "embedding": {"sentence_transformers"}}
# Fields that identify a model; the registry refuses a change of any of them under the same model id.
MODEL_IDENTITY = ("role", "provider", "family", "repo", "api_model", "quantization", "dimension")


class ConfigError(SystemExit):
    """The configuration file is invalid; the message names the key."""


@dataclass
class Settings:
    path: Path
    raw: dict
    profile: str
    env: dict = field(repr=False)

    # ---- profile
    @property
    def profile_cfg(self) -> dict:
        return self.raw["profiles"][self.profile]

    @property
    def protected(self) -> bool:
        return bool(self.profile_cfg.get("protected"))

    @property
    def schema(self) -> str:
        return self.profile  # PostgreSQL schema name

    @property
    def ns(self) -> str:
        return self.profile  # Neo4j namespace

    @property
    def registry_schema(self) -> str:
        return self.raw["postgres"].get("registry_schema", "agentee_registry")

    @property
    def graph_engine(self) -> str:
        return (self.raw.get("graph") or {}).get("engine", "neo4j")

    # ---- paths
    def resolve(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (self.path.parent / q).resolve()

    @property
    def corpus_name(self) -> str:
        return self.profile_cfg["corpus"]

    @property
    def corpus(self) -> dict:
        return self.raw["corpora"][self.corpus_name]

    @property
    def documents_dir(self) -> Path:
        return self.resolve(self.corpus["pdf_dir"])

    def domain_of(self, domain_id: str | None) -> str:
        """The document's domain id (the configured default when the CSV gives none); must be a configured domain."""
        d = domain_id or self.raw["default_domain"]
        if d not in self.raw["domains"]:
            raise SystemExit(f"unknown economic domain {d!r}; configured: {', '.join(self.raw['domains'])}")
        return d

    # ---- ontology (work plan A10)
    @property
    def ontology_id(self) -> str:
        return self.profile_cfg["ontology"]

    @property
    def ontology(self) -> dict:
        return {"ontology_id": self.ontology_id, **self.raw["ontologies"][self.ontology_id]}

    @property
    def ontology_path(self) -> Path:
        return self.resolve(self.ontology["path"])

    @cached_property
    def ontology_sha256(self) -> str:
        return hashlib.sha256(self.ontology_path.read_bytes()).hexdigest()

    # ---- models (work plan A2)
    def model(self, model_id: str) -> dict:
        """The configured model with its id: {"model_id": ..., "role": ..., "provider": ..., ...}."""
        return {"model_id": model_id, **self.raw["models"][model_id]}

    def agent_cfg(self, name: str) -> dict:
        """Agent settings for this profile: the defaults of `agents:` overridden by the profile's, with `model`."""
        return {**self.raw["agents"].get(name, {}), **self.profile_cfg["agents"][name]}

    def agent_model(self, name: str) -> dict:
        return self.model(self.agent_cfg(name)["model"])

    @property
    def embedding_model(self) -> dict:
        return self.model(self.profile_cfg["embedding"])

    @property
    def harness_cfg(self) -> dict:
        return self.raw.get("harness", {"max_observation_chars": 4000, "max_thought_chars": 300})

    # ---- connections (values never logged)
    def secret(self, name: str) -> str | None:
        return os.environ.get(name) or self.env.get(name)


def model_identity(m: dict) -> dict:
    return {k: m.get(k) for k in MODEL_IDENTITY}


def identity_sha256(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate(raw: dict, path: Path) -> None:
    """Raise ConfigError on the first problem found."""
    def fail(msg: str):
        raise ConfigError(f"{path.name}: {msg}")

    for key in ("postgres", "models", "ontologies", "agents", "profiles", "corpora", "domains", "default_domain"):
        if key not in raw:
            fail(f"missing top-level key {key!r}")
    if "database" not in raw["postgres"]:
        fail("postgres.database is required")
    if raw.get("graph", {}).get("engine", "neo4j") not in ("neo4j", "none"):
        fail("graph.engine must be neo4j or none")
    if raw["default_domain"] not in raw["domains"]:
        fail(f"default_domain {raw['default_domain']!r} is not in domains")

    _validate_waves(raw, fail)

    for mid, m in raw["models"].items():
        if not NAME_RE.match(str(mid)):
            fail(f"model id {mid!r}: lowercase letters, digits and _ only, starting with a letter")
        role = m.get("role")
        if role not in ROLES:
            fail(f"models.{mid}.role must be one of {', '.join(ROLES)}")
        if m.get("provider") not in PROVIDERS[role]:
            fail(f"models.{mid}.provider must be one of {', '.join(sorted(PROVIDERS[role]))} for role {role}")
        if not (m.get("repo") or m.get("api_model")):
            fail(f"models.{mid} needs repo (Hugging Face) or api_model (API)")
        if not m.get("family"):
            fail(f"models.{mid}.family is required")
        if role == "embedding" and not isinstance(m.get("dimension"), int):
            fail(f"models.{mid}.dimension (integer) is required for an embedding model")

    base = path.parent
    for oid, o in raw["ontologies"].items():
        if not NAME_RE.match(str(oid)):
            fail(f"ontology id {oid!r}: lowercase letters, digits and _ only, starting with a letter")
        if not o.get("path"):
            fail(f"ontologies.{oid}.path is required")
        p = Path(o["path"]) if Path(o["path"]).is_absolute() else base / o["path"]
        if not p.is_file():
            fail(f"ontologies.{oid}.path: file not found ({o['path']})")

    for name in AGENTS:
        if name not in raw["agents"]:
            fail(f"agents.{name} (defaults) is required")

    for prof, p in raw["profiles"].items():
        if not NAME_RE.match(str(prof)):
            fail(f"profile name {prof!r} is not a valid schema name")
        where = f"profiles.{prof}"
        if p.get("corpus") not in raw["corpora"]:
            fail(f"{where}.corpus {p.get('corpus')!r} is not in corpora")
        if p.get("ontology") not in raw["ontologies"]:
            fail(f"{where}.ontology {p.get('ontology')!r} is not in ontologies")
        emb = p.get("embedding")
        if emb not in raw["models"] or raw["models"][emb]["role"] != "embedding":
            fail(f"{where}.embedding {emb!r} must be a model with role embedding")
        agents = p.get("agents") or {}
        for name in AGENTS:
            mid = (agents.get(name) or {}).get("model")
            if mid not in raw["models"] or raw["models"][mid]["role"] != "generative":
                fail(f"{where}.agents.{name}.model {mid!r} must be a model with role generative")
        tri = p.get("triage") or {}
        if tri.get("enabled"):
            mp = Path(tri.get("model") or "")
            if not tri.get("model") or not (mp if mp.is_absolute() else base / mp).is_file():
                fail(f"{where}.triage.model: file not found ({tri.get('model')})")
        extra = set(agents) - set(AGENTS)
        if extra:
            fail(f"{where}.agents: unknown agent(s) {', '.join(sorted(extra))}")


def _validate_waves(raw: dict, fail) -> None:
    """Corpus-wave settings (work plan A14-A19). All optional, so a configuration without waves still loads."""
    smp = raw.get("sampling") or {}
    rate = smp.get("rate")
    if rate is not None and not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and 0 < rate <= 1):
        fail("sampling.rate must be a number in (0, 1]")
    core = smp.get("core_issuers", [])
    if not isinstance(core, list) or not all(isinstance(x, str) and x for x in core):
        fail("sampling.core_issuers must be a list of LEI or ISIN strings")
    hops = (raw.get("pruning") or {}).get("max_hops", "half_diameter")
    if hops != "half_diameter" and (not isinstance(hops, int) or isinstance(hops, bool) or hops < 1):
        fail('pruning.max_hops must be an integer >= 1 or "half_diameter"')
    for cid, c in raw["corpora"].items():
        d = c.get("docling")
        if d is None:
            continue
        if not isinstance(d, dict) or not isinstance(d.get("version"), str) or not d["version"]:
            fail(f"corpora.{cid}.docling.version (string) is required")
        for k in ("ocr", "table_structure"):
            if not isinstance(d.get(k, True), bool):
                fail(f"corpora.{cid}.docling.{k} must be true or false")
        w = d.get("workers", 1)
        if not isinstance(w, int) or isinstance(w, bool) or w < 1:
            fail(f"corpora.{cid}.docling.workers must be an integer >= 1")
        if c.get("metadata_dir") is not None and not isinstance(c["metadata_dir"], str):
            fail(f"corpora.{cid}.metadata_dir must be a path")


def load_settings(profile: str, path: Path | None = None) -> Settings:
    path = Path(path or os.environ.get("AGENTEE_CONFIG") or DEFAULT_CONFIG).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate(raw, path)
    if profile not in raw["profiles"]:
        raise ConfigError(f"unknown profile {profile!r}; known: {', '.join(raw['profiles'])}")
    env_file = (path.parent / raw.get("env_file", "../.authentications/.env")).resolve()
    env = dict(dotenv_values(env_file)) if env_file.exists() else {}
    return Settings(path=path, raw=raw, profile=profile, env=env)
