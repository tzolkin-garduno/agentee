"""Step 1 of the v0.2 work plan: agentee.yaml validation, per-agent models, ontology parameter, registry bindings.

The registry tests run against PostgreSQL in a throwaway registry schema (dropped afterwards); they are skipped when
EE_PG_DSN is not configured. Run: ../.venv/bin/python -m pytest tests/test_config_registry.py
"""
from __future__ import annotations

import copy
import uuid
from pathlib import Path

import pytest
import yaml

from agentee import config as cfgmod
from agentee.config import ConfigError, DEFAULT_CONFIG, load_settings
from agentee.queries import catalog, q, statements


def write_cfg(tmp_path: Path, mutate=None) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    base = DEFAULT_CONFIG.parent
    raw["env_file"] = str((base / raw["env_file"]).resolve())
    for o in raw["ontologies"].values():
        o["path"] = str((base / o["path"]).resolve())
    for c in raw["corpora"].values():
        c["pdf_dir"] = str((base / c["pdf_dir"]).resolve())
    if mutate:
        mutate(raw)
    p = tmp_path / "agentee.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


# ---------------------------------------------------------------- configuration
def test_default_config_loads_every_profile():
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for prof in raw["profiles"]:
        s = load_settings(prof)
        assert s.schema == s.ns == prof
        assert s.embedding_model["model_id"] == "bge_m3" and s.embedding_model["dimension"] == 1024
        assert s.ontology_path.is_file() and len(s.ontology_sha256) == 64
        for a in cfgmod.AGENTS:
            assert s.agent_model(a)["role"] == "generative"
            assert {"effort", "max_steps", "model"} <= set(s.agent_cfg(a))


def test_qwen_profiles_use_the_current_qwen_and_bge_m3():
    s = load_settings("qwen_test")
    assert s.agent_model("extractor")["repo"] == "mlx-community/Qwen3.5-35B-A3B-8bit"
    assert s.embedding_model["repo"] == "BAAI/bge-m3"
    assert s.ontology["ontology_id"] == "ee_v0_9_3" and s.ontology_path.name == "Economic_Ecosystem_Ontology_v0_9_3.ttl"


def test_profile_overrides_agent_defaults(tmp_path):
    def m(raw):
        raw["profiles"]["qwen_test"]["agents"]["verifier"]["max_batch"] = 5
    s = load_settings("qwen_test", write_cfg(tmp_path, m))
    assert s.agent_cfg("verifier")["max_batch"] == 5
    assert s.agent_cfg("verifier")["effort"] == "medium"          # default kept


def test_wave_settings_are_optional_and_loaded(tmp_path):
    s = load_settings("qwen_full")
    assert s.raw["sampling"]["rate"] == 0.378 and s.raw["pruning"]["max_hops"] == "half_diameter"
    assert s.corpus["docling"] == {"version": "2.145.0", "ocr": True, "table_structure": True, "workers": 4}

    def m(raw):
        for k in ("rate", "core_issuers"):
            raw["sampling"].pop(k)
        raw.pop("pruning")
        raw["corpora"]["car_manufacture"].pop("docling")
    load_settings("qwen_full", write_cfg(tmp_path, m))       # a configuration without waves still loads


def test_koeema_contract_keys():
    """Koeema reads profiles, postgres.database and env_file through load_settings (dependency log §1)."""
    s = load_settings("qwen_test")
    assert DEFAULT_CONFIG.name == "agentee.yaml"
    assert "qwen_full" in s.raw["profiles"] and s.raw["postgres"]["database"] == "agentee"
    assert callable(s.secret)


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r["profiles"]["qwen_test"].update(ontology="nope"), "ontology 'nope' is not in ontologies"),
    (lambda r: r["profiles"]["qwen_test"].update(embedding="qwen35_a3b_8bit"), "must be a model with role embedding"),
    (lambda r: r["profiles"]["qwen_test"]["agents"]["extractor"].update(model="bge_m3"), "role generative"),
    (lambda r: r["profiles"]["qwen_test"]["agents"].update(triager={"model": "qwen35_a3b_8bit"}), "unknown agent"),
    (lambda r: r["models"]["bge_m3"].pop("dimension"), "dimension (integer) is required"),
    (lambda r: r["models"]["qwen35_a3b_8bit"].update(provider="ollama"), "provider must be one of"),
    (lambda r: r["ontologies"]["ee_v0_9_3"].update(path="/nonexistent.ttl"), "file not found"),
    (lambda r: r["profiles"].update({"Bad-Name": r["profiles"]["qwen_test"]}), "not a valid schema name"),
    (lambda r: r.pop("ontologies"), "missing top-level key 'ontologies'"),
    (lambda r: r["sampling"].update(rate=0), "sampling.rate must be a number in (0, 1]"),
    (lambda r: r["sampling"].update(rate=1.5), "sampling.rate must be a number in (0, 1]"),
    (lambda r: r["sampling"].update(core_issuers="FR0000131906"), "sampling.core_issuers must be a list"),
    (lambda r: r["pruning"].update(max_hops=0), "pruning.max_hops must be an integer >= 1"),
    (lambda r: r["pruning"].update(max_hops="diameter"), "pruning.max_hops must be an integer >= 1"),
    (lambda r: r["corpora"]["car_manufacture"]["docling"].pop("version"), "docling.version (string) is required"),
    (lambda r: r["corpora"]["car_manufacture"]["docling"].update(ocr="yes"), "docling.ocr must be true or false"),
    (lambda r: r["corpora"]["car_manufacture"]["docling"].update(workers=0), "docling.workers must be an integer"),
])
def test_invalid_config_is_refused(tmp_path, mutate, message):
    with pytest.raises(ConfigError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_settings("qwen_test", write_cfg(tmp_path, mutate))


def test_make_llms_shares_one_client_per_model(monkeypatch):
    from agentee import llm

    made = []

    class Fake:
        def __init__(self, s, cfg):
            made.append(cfg["model_id"])
            self.model_id = cfg["model_id"]

    monkeypatch.setitem(llm.CLIENTS, "local_mlx", Fake)
    out = llm.make_llms(load_settings("qwen_test"))
    assert made == ["qwen35_a3b_8bit"] and len({id(v) for v in out.values()}) == 1


# ---------------------------------------------------------------- query catalogue (step 1 subset)
def test_registry_queries_compose():
    assert all(e["language"] in ("postgresql", "cypher") for e in catalog().values())
    text = q("registry.model_get", registry="reg_x").as_string(None)
    assert '"reg_x".models' in text and "%(model_id)s" in text
    ddl = [st.as_string(None) for st in statements("ddl.registry", registry="reg_x")]
    assert ddl[0] == 'CREATE SCHEMA IF NOT EXISTS "reg_x"' and "'{}'::jsonb" in ddl[3]


# ---------------------------------------------------------------- registry (PostgreSQL)
@pytest.fixture
def reg(tmp_path):
    s0 = load_settings("qwen_test")
    if not s0.secret("EE_PG_DSN"):
        pytest.skip("EE_PG_DSN not configured")
    from agentee import db

    name = f"agentee_registry_test_{uuid.uuid4().hex[:8]}"

    def settings(mutate=None):
        def m(raw):
            raw["postgres"]["registry_schema"] = name
            if mutate:
                mutate(raw)
        d = tmp_path / uuid.uuid4().hex
        d.mkdir()
        return load_settings("qwen_test", write_cfg(d, m))

    def connect(s):
        return db.connect(s)

    yield settings, connect
    with db.connect(s0, autocommit=True) as c:
        c.execute(q("registry.drop", registry=name))


def _register(reg, mutate=None):
    from agentee import registry

    settings, connect = reg
    s = settings(mutate)
    with connect(s) as c:
        out = registry.register_all(c, s)
        c.commit()
    return out


def test_registry_registers_then_is_idempotent(reg):
    first = _register(reg)
    assert {m["model_id"]: m["status"] for m in first["models"]} == {"bge_m3": "registered", "qwen35_a3b_8bit": "registered"}
    assert first["run"]["status"] == "registered" and first["ontology"]["status"] == "registered"
    qwen = next(m for m in first["models"] if m["model_id"] == "qwen35_a3b_8bit")
    assert qwen["revision"] and len(qwen["revision"]) == 40           # HF commit sha recorded
    second = _register(reg)
    assert {m["status"] for m in second["models"]} == {"unchanged"} and second["run"]["status"] == "unchanged"


def test_serving_settings_may_change(reg):
    _register(reg)
    out = _register(reg, lambda r: r["models"]["qwen35_a3b_8bit"].update(
        batch_size=r["models"]["qwen35_a3b_8bit"].get("batch_size", 1) + 1))
    assert next(m for m in out["models"] if m["model_id"] == "qwen35_a3b_8bit")["status"] == "settings updated"


def test_changed_model_identity_is_refused(reg):
    from agentee.registry import RegistryError

    _register(reg)
    with pytest.raises(RegistryError, match="changed: quantization"):
        _register(reg, lambda r: r["models"]["qwen35_a3b_8bit"].update(quantization="4bit"))


def test_changed_ontology_file_is_refused(reg, tmp_path):
    from agentee.registry import RegistryError

    _register(reg)
    src = Path(load_settings("qwen_test").ontology_path)
    edited = tmp_path / "edited.ttl"
    edited.write_text(src.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="another file content"):
        _register(reg, lambda r: r["ontologies"]["ee_v0_9_3"].update(path=str(edited)))


def test_changed_run_binding_is_refused(reg):
    from agentee.registry import RegistryError

    _register(reg)
    def other_model(r):
        r["models"]["qwen_other"] = copy.deepcopy(r["models"]["qwen35_a3b_8bit"]) | {"quantization": "4bit"}
        r["profiles"]["qwen_test"]["agents"]["verifier"]["model"] = "qwen_other"
    with pytest.raises(RegistryError, match="verifier model: qwen35_a3b_8bit → qwen_other"):
        _register(reg, other_model)
