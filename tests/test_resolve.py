"""Resolver v0.2 task text (work plan §4.7): the closest candidates carry their profile. No database, no model."""
from __future__ import annotations

from datetime import datetime

from agentee.resolve import task_text


def test_inline_profiles_in_the_task():
    doc = {"doc_id": "D1", "keyword_search": "RENAULT", "published_at": datetime(2009, 10, 15), "description": "t"}
    group = {"surfaces": {"Renault SAS"}, "layer": "org", "cls": "Firm", "naming": "named", "contexts": ["ctx"]}
    cands = [{"entity_id": "iss:A", "name": "RENAULT", "cls": "Firm", "is_issuer": True, "trigram": 0.8, "cosine": 0.9},
             {"entity_id": "org_b", "name": "Renault Trucks", "cls": "Firm", "is_issuer": False, "trigram": 0.6,
              "cosine": 0.85}]
    prof = {"iss:A": {"aliases": ["RENAULT", "RENAULT SA"], "lei": "969500", "profile_note": None,
                      "seen_in": [{"doc": "D0", "context": "Renault a signé"}], "relations": {"controls": 3}}}
    t = task_text(doc, group, cands, prof)
    block = t.split("- iss:A:")[1].split("- org_b:")[0]
    assert "PROFILE" in block and "aliases: RENAULT; RENAULT SA" in block and "LEI 969500" in block
    assert "seen in D0: Renault a signé" in block and "relations: controls 3" in block
    assert "PROFILE" not in t.split("- org_b:")[1]             # beyond inline_profiles: listed only
    assert "PROFILE" not in task_text(doc, group, cands)       # no profiles given: v0.1 layout
