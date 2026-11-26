"""Does drawing qwen_full's sample again give the v0.1 sample? (Before the whole qwen_full run is redone in v0.2.)

Draws the sample with the current code and configuration into a throwaway profile (copy of qwen_full, own schema and
registry, dropped afterwards), rescoring every candidate chunk with bge-m3, and compares the picks with
results/qwen_full_v0_1_sample.json (saved from the v0.1 schema).
  HF_HUB_OFFLINE=1 ../.venv/bin/python tests/check_sample_redraw.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agentee import db, registry, sample                       # noqa: E402
from agentee.config import load_settings                        # noqa: E402
from agentee.queries import q                                   # noqa: E402
from conftest import write_config                               # noqa: E402

REF = Path(__file__).resolve().parents[1] / "results/qwen_full_v0_1_sample.json"


def main() -> None:
    ref = json.loads(REF.read_text())
    old = {r["chunk_id"]: r for r in ref["chunks"]}
    name = f"zz_sample_{uuid.uuid4().hex[:6]}"

    def m(raw):
        raw["profiles"][name] = dict(raw["profiles"]["qwen_full"])
    cfg = write_config(Path(tempfile.mkdtemp()), m, registry=f"{name}_registry")
    s = load_settings(name, cfg)
    try:
        with db.connect(s) as c:
            registry.register_all(c, s)
            c.commit()
        db.init_schema(s)
        r = sample.run(s, None, None, True)
        with db.connect(s) as c:
            new = {x["chunk_id"]: x for x in c.execute("SELECT chunk_id, score, picked_by FROM sample_chunks")}
            docs = {x["doc_id"]: x["decision"] for x in c.execute("SELECT doc_id, decision FROM sample_documents")}
    finally:
        with db.connect(s, autocommit=True) as c:
            c.execute(q("run.drop_schema", run=name))
            c.execute(q("registry.drop", registry=s.registry_schema))
    po = {k for k, v in old.items() if v["picked_by"]}
    pn = {k for k, v in new.items() if v["picked_by"]}
    od = {x["doc_id"]: x["decision"] for x in ref["documents"]}
    diffs = [abs(float(new[k]["score"]) - float(old[k]["score"])) for k in set(old) & set(new)]
    print(json.dumps(r, default=str))
    print(f"candidate chunks: v0.1 {len(old)}, now {len(new)}, same ids {set(old) == set(new)}")
    print(f"document decisions identical: {od == docs}")
    print(f"picked: v0.1 {len(po)}, now {len(pn)}, in both {len(po & pn)}, only v0.1 {len(po - pn)}, only now {len(pn - po)}")
    print(f"score difference: max {max(diffs):.2e}, mean {sum(diffs) / len(diffs):.2e}")
    print(f"same picked_by for every chunk: {all(old[k]['picked_by'] == new.get(k, {}).get('picked_by') for k in old)}")


if __name__ == "__main__":
    main()


def check_allocation(budget: int = 4000) -> None:
    """The allocation on v0.1's stored scores (identical to a fresh rescore, see main) gives v0.1's picks exactly?
    No model, a second: ../.venv/bin/python -c 'import tests.check_sample_redraw as c; c.check_allocation()'"""
    from agentee.config import load_settings as _ls
    ref = json.loads(REF.read_text())
    chunks = [{"chunk_id": r["chunk_id"], "issuer": r["issuer"], "year": r["year"], "score": float(r["score"])}
              for r in ref["chunks"]]
    sample.allocate(chunks, budget, _ls("qwen_full").raw["sampling"]["min_per_cell"])
    old = {r["chunk_id"]: r["picked_by"] for r in ref["chunks"]}
    same = sum(old[c["chunk_id"]] == c.get("picked_by") for c in chunks)
    print(f"allocation with budget {budget} on the v0.1 scores: {same} of {len(chunks)} chunks with the same "
          f"picked_by; picked {sum(1 for c in chunks if c.get('picked_by'))}")
