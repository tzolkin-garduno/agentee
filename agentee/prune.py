"""Pruning of tail primitives after a wave's run (work plan A19, W7; `cli graph prune`).

Anchors are the primitives with a mention in a core document (or an edge from one). Every structural edge of the
PostgreSQL mirror is read as an undirected link. A breadth-first search starts from all anchors at once and runs until
its frontier is empty (as Koeema's δ search), so every primitive gets its distance to the nearest anchor, or none when
its connected piece holds no anchor. A primitive is kept when that distance is at most max_hops, otherwise pruned:
  no_anchor   its connected piece holds no anchor;
  too_far     every anchor is further than max_hops.
max_hops (`pruning.max_hops` in agentee.yaml) is an integer >= 1 or "half_diameter" = ceil(d / 2), d the diameter of
the largest connected piece, recomputed on every call (user, 2026-11-23). An edge is projected only when both ends are
kept.

Soft: nothing is deleted. The decisions go to `graph_pruned` (replaced on every call, so the result depends only on the
mirror and the setting) and one row per call to `prune_runs`; the mirror, mentions, relations and registry stay whole.
The engine is then rebuilt from the mirror minus the pruned primitives (`mirror.nodes|edges|memberships` skip them), so
`graph check` compares the engine with that same view.
"""
from __future__ import annotations

import json
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from agentee import db, graph
from agentee.queries import q
from agentee.sample_wave import PIPELINE_DIR

EXAMPLES = 15
CHUNK = 256


def _adjacency(uids: list[str], edges: list[tuple[str, str]]) -> list[set[int]]:
    ix = {u: i for i, u in enumerate(uids)}
    adj = [set() for _ in uids]
    for a, b in edges:
        i, j = ix[a], ix[b]
        if i != j:
            adj[i].add(j)
            adj[j].add(i)
    return adj


def diameter(adj: list[set[int]]) -> tuple[int, int]:
    """(diameter, size) of the largest connected piece, exact: a breadth-first search from each of its primitives."""
    n = len(adj)
    if n == 0:
        return 0, 0
    rows = [i for i, nb in enumerate(adj) for _ in nb]
    cols = [j for nb in adj for j in nb]
    m = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n)).tocsr()
    _, label = connected_components(m, directed=False)
    big = np.flatnonzero(label == np.bincount(label).argmax())
    sub = m[big][:, big]
    d = 0
    for k in range(0, len(big), CHUNK):
        dist = shortest_path(sub, directed=False, unweighted=True, indices=np.arange(k, min(k + CHUNK, len(big))))
        d = max(d, int(dist.max()))                      # one piece: every distance is finite
    return d, len(big)


def distances(adj: list[set[int]], anchors: set[int]) -> list[int | None]:
    """Hops from the nearest anchor; the search halts when a level reaches no new primitive. None = unreachable."""
    dist: list[int | None] = [None] * len(adj)
    frontier = deque(sorted(anchors))
    for a in anchors:
        dist[a] = 0
    while frontier:
        i = frontier.popleft()
        for j in adj[i]:
            if dist[j] is None:
                dist[j] = dist[i] + 1
                frontier.append(j)
    return dist


def decide(uids: list[str], edges: list[tuple[str, str]], anchors: set[str], setting) -> dict:
    """The pruning decision on a graph, without the database: hops used, distances, pruned primitives with reasons."""
    adj = _adjacency(uids, edges)
    d, size = diameter(adj)
    hops = max(1, math.ceil(d / 2)) if setting == "half_diameter" else int(setting)
    ix = {u: i for i, u in enumerate(uids)}
    dist = distances(adj, {ix[a] for a in anchors if a in ix})
    pruned = {u: ("no_anchor" if dist[i] is None else "too_far", dist[i])
              for i, u in enumerate(uids) if dist[i] is None or dist[i] > hops}
    skipped = sum(1 for a, b in edges if a in pruned or b in pruned)
    return {"setting": setting, "diameter": d, "largest_piece": size, "max_hops": hops,
            "distance": dict(zip(uids, dist)), "pruned": pruned, "edges_skipped": skipped}


def run(s, dry_run: bool = False, out_dir: Path | None = None) -> dict:
    """Recompute the pruning of the run from its mirror; write it and rebuild the engine unless dry_run."""
    setting = (s.raw.get("pruning") or {}).get("max_hops", "half_diameter")
    with db.connect(s) as conn:
        nodes = conn.execute(q("prune.nodes")).fetchall()
        edges = [(r["src_uid"], r["dst_uid"]) for r in conn.execute(q("prune.edges"))]
        anchors = {r["uid"] for r in conn.execute(q("prune.anchors"))}
    uids = [n["uid"] for n in nodes]
    r = decide(uids, edges, anchors, setting)
    pruned, dist = r["pruned"], r["distance"]
    counts = {"nodes": len(uids), "edges": len(edges), "anchors": len(anchors & set(uids)),
              "kept": len(uids) - len(pruned), "pruned": len(pruned), "edges_skipped": r["edges_skipped"]}
    report = {"profile": s.profile, "dry_run": dry_run, "max_hops_setting": str(setting), "diameter": r["diameter"],
              "largest_piece": r["largest_piece"], "max_hops": r["max_hops"], **counts,
              "pruned_by_reason": dict(Counter(v[0] for v in pruned.values())),
              "kept_by_distance": dict(sorted(Counter(dist[u] for u in uids if u not in pruned).items())),
              "pruned_too_far_by_distance": dict(sorted(Counter(v[1] for v in pruned.values()
                                                                if v[0] == "too_far").items())),
              "examples": _examples(nodes, anchors, pruned, dist)}
    if not dry_run:
        with db.connect(s) as conn, conn.transaction():
            conn.execute(q("prune.clear"))
            rid = conn.execute(q("prune.run_insert"), {"max_hops_setting": str(setting), "diameter": r["diameter"],
                                                       "max_hops": r["max_hops"], **counts}).fetchone()["prune_run_id"]
            with conn.cursor() as cur:
                cur.executemany(q("prune.insert"), [{"uid": u, "reason": why, "distance": d, "max_hops": r["max_hops"],
                                                     "prune_run_id": rid} for u, (why, d) in sorted(pruned.items())])
        report["prune_run_id"] = rid
        report["engine"] = graph.rebuild(s)
    out = out_dir or PIPELINE_DIR / "results" / "prune" / s.profile
    out.mkdir(parents=True, exist_ok=True)
    (out / "prune_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    (out / "prune_report.md").write_text(_md(report))
    report["report"] = str(out / "prune_report.md")
    return report


def _examples(nodes, anchors, pruned, dist) -> dict:
    name = {n["uid"]: f"{n['name']} ({n['layer']})" for n in nodes}
    kept_far = sorted((u for u in name if u not in pruned and dist[u]), key=lambda u: (-dist[u], u))
    return {"anchors": [name[u] for u in sorted(anchors & set(name))[:EXAMPLES]],
            "kept_through_hops": [[name[u], dist[u]] for u in kept_far[:EXAMPLES]],
            "pruned_no_anchor": [name[u] for u, v in sorted(pruned.items()) if v[0] == "no_anchor"][:EXAMPLES],
            "pruned_too_far": [[name[u], v[1]] for u, v in sorted(pruned.items()) if v[0] == "too_far"][:EXAMPLES]}


def _md(r: dict) -> str:
    ex = r["examples"]
    lines = [f"# Pruning report, {r['profile']}{' (dry run)' if r['dry_run'] else ''}", "",
             f"max_hops setting `{r['max_hops_setting']}`: diameter {r['diameter']} (largest connected piece, "
             f"{r['largest_piece']} primitives), hops used **{r['max_hops']}**.", "",
             "| primitives | edges | anchors | kept | pruned | edges skipped |", "|---|---|---|---|---|---|",
             f"| {r['nodes']} | {r['edges']} | {r['anchors']} | {r['kept']} | {r['pruned']} | {r['edges_skipped']} |",
             "", f"Pruned by reason: {r['pruned_by_reason'] or 'none'}.",
             f"Kept by distance to the nearest anchor: {r['kept_by_distance']}.",
             f"Pruned as too far, by distance: {r['pruned_too_far_by_distance'] or 'none'}.", ""]
    for title, key in (("Anchors", "anchors"), ("Kept through hops (furthest first)", "kept_through_hops"),
                       ("Pruned, no anchor in their piece", "pruned_no_anchor"),
                       ("Pruned, too far", "pruned_too_far")):
        lines += [f"## {title}", ""] + [f"- {x[0]}, {x[1]} hops" if isinstance(x, list) else f"- {x}"
                                         for x in ex[key]] + (["- none"] if not ex[key] else []) + [""]
    return "\n".join(lines)
