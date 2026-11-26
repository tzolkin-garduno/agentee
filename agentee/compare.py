"""Compare two profiles (e.g. qwen_full against opus_full) on the accepted graph in PostgreSQL.

Edges are matched as (doc_id, predicate, subject key, object key), symmetric predicates unordered.
An entity key is its normalised name (issuers: their registry id), so entity ids need not agree across profiles.
Run: python -m agentee.compare --ref opus_full --test qwen_full [--out results/compare.md]
"""
from __future__ import annotations

import argparse
import collections

from agentee import db
from agentee.config import load_settings
from agentee.ontology import SYMMETRIC
from agentee.queries import q
from agentee.text import norm_name



def key(eid, name, layer, iss):
    return eid if iss else f"{layer}:{norm_name(name, layer)}"


def load(profile: str) -> dict:
    s = load_settings(profile)
    with db.connect(s) as c:
        edges = set()
        for r in c.execute(q("compare.accepted_edges")):
            a, b = key(r["s_id"], r["s_name"], r["s_layer"], r["s_iss"]), key(r["o_id"], r["o_name"], r["o_layer"], r["o_iss"])
            if r["predicate"] in SYMMETRIC and b < a:
                a, b = b, a
            edges.add((r["doc_id"], r["predicate"], a, b))
        calls = c.execute(q("compare.calls_by_agent")).fetchall()
        runs = c.execute(q("compare.runs_by_status")).fetchall()
        rules = c.execute(q("compare.resolution_rules")).fetchall()
        rel = c.execute(q("compare.relations_by_status")).fetchall()
        ents = c.execute(q("compare.entities_by_kind")).fetchall()
        model = c.execute(q("compare.models")).fetchall()
    return {"edges": edges, "calls": calls, "runs": runs, "rules": rules, "rel": rel, "ents": ents, "model": model}


def prf(test: set, ref: set) -> tuple[float, float, float]:
    tp = len(test & ref)
    p = tp / len(test) if test else 0.0
    r = tp / len(ref) if ref else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def report(ref_name: str, test_name: str) -> str:
    ref, test = load(ref_name), load(test_name)
    L = [f"# {test_name} against {ref_name}", ""]
    L += ["## Accepted edges (matched on document, predicate and normalised endpoint names)", "",
          f"| Predicate | {ref_name} | {test_name} | both | precision | recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for p in ("controls", "coordinatesWith", "hasComplementarityWith", None):
        R = {e for e in ref["edges"] if p is None or e[1] == p}
        T = {e for e in test["edges"] if p is None or e[1] == p}
        pr, rc, f = prf(T, R)
        L.append(f"| {p or '**all**'} | {len(R)} | {len(T)} | {len(R & T)} | {pr:.2f} | {rc:.2f} | {f:.2f} |")
    # organizational layer: actor sets and coordination pairs
    actors = lambda E: {x for e in E for x in (e[2], e[3]) if not x.startswith("tech:")}
    coord = lambda E: {(e[2], e[3]) for e in E if e[1] == "coordinatesWith"}
    ja = lambda a, b: len(a & b) / len(a | b) if a | b else 1.0
    L += ["", "## Organizational layer", "",
          f"- Actors with an accepted edge: {ref_name} {len(actors(ref['edges']))}, {test_name} {len(actors(test['edges']))}, "
          f"Jaccard {ja(actors(ref['edges']), actors(test['edges'])):.2f}",
          f"- Coordination pairs (all documents): Jaccard {ja(coord(ref['edges']), coord(test['edges'])):.2f}"]
    for name, d in ((ref_name, ref), (test_name, test)):
        L += ["", f"## {name}", "",
              "- Models: " + ", ".join(f"{m['model_id']} [{m['served_model']}] ({m['n']})" for m in d["model"]),
              "- Model calls: " + ", ".join(f"{c['agent']} {c['n']} calls, {float(c['sec'] or 0):.0f} s, "
                                           f"{c['i'] or 0} in / {c['o'] or 0} out" for c in d["calls"]),
              "- Agent runs: " + ", ".join(f"{r['agent']} {r['status']} {r['n']} (mean steps {float(r['st'] or 0):.1f})"
                                          for r in d["runs"]),
              "- Resolution: " + ", ".join(f"{r['rule']}/{r['decision']} {r['n']}" for r in d["rules"]),
              "- Relations: " + ", ".join(f"{r['status']} {r['n']}" for r in d["rel"]),
              "- Entities: " + ", ".join(f"{e['layer']}/{e['naming']} {e['n']}" for e in d["ents"])]
    only_ref = sorted(ref["edges"] - test["edges"])
    only_test = sorted(test["edges"] - ref["edges"])
    L += ["", f"## Coordination and complementarity edges only in {ref_name} (sample)", ""] + \
         [f"- {e[0]} {e[1]}: {e[2]} — {e[3]}" for e in only_ref if e[1] != "controls"][:25]
    L += ["", f"## Coordination and complementarity edges only in {test_name} (sample)", ""] + \
         [f"- {e[0]} {e[1]}: {e[2]} — {e[3]}" for e in only_test if e[1] != "controls"][:25]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="opus_full")
    ap.add_argument("--test", default="qwen_full")
    ap.add_argument("--out")
    a = ap.parse_args()
    text = report(a.ref, a.test)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
