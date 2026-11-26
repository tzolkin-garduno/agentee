"""Triage (work plan §4.9): threshold choice, config check, and skipping in the pipeline with the scripted model."""
from __future__ import annotations

import os

import numpy as np
import pytest

from agentee import db, pipeline, triage
from agentee.config import ConfigError, load_settings
from agentee.queries import q

from conftest import write_config


def test_threshold_keeps_the_target_recall():
    y = np.array([1] * 20 + [0] * 20)
    sc = np.concatenate([np.linspace(0.3, 1.0, 20), np.linspace(0.0, 0.5, 20)])
    t = triage.threshold_for_recall(sc, y, 0.95)
    assert (sc[y == 1] >= t).mean() >= 0.95 and (sc[y == 1] >= t).sum() == 19


def test_enabled_triage_needs_its_model_file(tmp_path):
    def m(raw):
        raw["profiles"]["qwen_test"]["triage"] = {"enabled": True, "model": "models/nope.json"}
    with pytest.raises(ConfigError, match="triage.model: file not found"):
        load_settings("qwen_test", write_config(tmp_path, m))


def test_saved_model_matches_the_profile_embedding():
    s = load_settings("qwen_test")
    model = triage.load(s, s.profile_cfg["triage"]["model"])
    assert model["dimension"] == s.embedding_model["dimension"] and 0 < model["threshold"] < 1


@pytest.mark.skipif(not os.environ.get("AGENTEE_E2E"), reason="set AGENTEE_E2E=1")
def test_pipeline_skips_what_triage_skips(temp_run):
    from test_pipeline_mock import counts, ingest, llms, rows
    s = temp_run
    s.raw["profiles"][s.profile]["triage"] = {"enabled": True, "model": str(triage.MODEL_DIR / "triage_bge_m3_v0_1_qwen_full.json"),
                                             "threshold": 0.5}
    ingest(s)
    pipeline.run(s, llms(s), rows(s), "COMMITTED", 0, echo=lambda m: None)
    with db.connect(s) as c:
        n = lambda sql: c.execute(sql).fetchone()["n"]
        skipped = n("SELECT count(*) n FROM triage_decisions WHERE skipped")
        assert skipped > 0 and n("SELECT count(*) n FROM triage_decisions") == n("SELECT count(*) n FROM chunks WHERE selected")
        assert n("SELECT count(*) n FROM chunks WHERE status = 'SKIPPED'") == skipped
        assert n("""SELECT count(*) n FROM agent_runs a JOIN chunks k ON k.chunk_id = split_part(a.task_key, '#', 1)
                    WHERE a.agent = 'extractor' AND k.status = 'SKIPPED'""") == 0
    assert {st for _, st in rows(s)} == {"COMMITTED"} and counts(s)["mentions"] > 0
