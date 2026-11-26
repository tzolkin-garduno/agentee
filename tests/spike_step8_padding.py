"""Build step 8 diagnostic: is the batched/sequential difference rounding, or padding of unequal prompts?

For each of the first N extractor prompts of qwen_test: the sequential answer, then a batch of 4 identical copies
(no padding: same length), then the prompt in a batch with 3 different prompts (padding). Counts how many answers
equal the sequential one in each case, and the items each answer carries.
  HF_HUB_OFFLINE=1 ../.venv/bin/python tests/spike_step8_padding.py [--n 4]
"""
from __future__ import annotations

import argparse
import json

from agentee.config import load_settings
from agentee.llm_local import QwenEngine

from spike_step8 import prompts, run_batched, run_sequential


def items(text: str) -> tuple[int, int]:
    a = json.loads(text)["action"]
    return (len(a["answer"]["mentions"]), len(a["answer"]["relations"])) if a["tool"] == "final_answer" else (-1, -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--prefill", type=int, default=None, help="prefill batch size (1 = each prompt read alone)")
    a = ap.parse_args()
    s = load_settings("qwen_test")
    allp, schema = prompts(s, 16)
    sj = schema.model_json_schema()
    engine = QwenEngine(s.agent_model("extractor")["repo"])
    run_sequential(engine, allp[:1], sj, 8192)                       # warm-up
    same_ident = same_mixed = total = 0
    for i in range(a.n):
        seq, _ = run_sequential(engine, [allp[i]], sj, 8192)
        ident, _ = run_batched(engine, [allp[i]] * 4, sj, 8192, 4)
        others = [allp[(i + k) % len(allp)] for k in (5, 9, 13)]
        mixed, _ = run_batched(engine, [allp[i]] + others, sj, 8192, 4, prefill=a.prefill)
        lens = [len(engine._render(x[0], [{"role": "user", "content": x[1]}])) for x in [allp[i]] + others]
        si = sum(o == seq[0] for o in ident)
        sm = int(mixed[0] == seq[0])
        same_ident += si
        same_mixed += sm
        total += 1
        sid = int(mixed[0] == ident[0])
        same_as_ident = locals().setdefault("same_as_ident", [])
        same_as_ident.append(sid)
        print(f"prompt {i}: sequential items {items(seq[0])} | 4 identical copies: {si}/4 equal to sequential, items "
              f"{[items(o) for o in ident]} | with 3 other prompts (lengths {lens}): equal to sequential {bool(sm)}, "
              f"equal to identical-copies answer {bool(sid)}, items {items(mixed[0])}")
    print(f"\nidentical copies equal to sequential: {same_ident}/{4 * total}; in a mixed batch: {same_mixed}/{total}")


if __name__ == "__main__":
    main()
