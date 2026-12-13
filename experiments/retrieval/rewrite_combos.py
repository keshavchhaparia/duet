"""Cheap local query combinations, to see how much of the gap to an LLM rewrite they close.

No LLM calls: rcd1 rewrites are recomputed locally; the window queries are free.

    PYTHONPATH=.:experiments/retrieval uv run python experiments/retrieval/rewrite_combos.py
"""
import json

import numpy as np

from domains import DATA, DOMAINS
from query_eval import Retriever, kbtrigger, load


def main():
    kb = kbtrigger()
    out = {}
    for d in DOMAINS:
        cases = [c for c in load(d) if c["need_kb"] and c["gen_need_kb"] and c["gold"]]
        retr = Retriever(d)
        rcd1 = [kb.rewrite(c["messages"]) for c in cases]
        last_agent = [next((m["content"] for m in reversed(c["messages"][:-1]) if m["role"] == "assistant"), "")
                      for c in cases]
        au = [" ".join(m["content"] for m in c["messages"][-2:]) for c in cases]
        variants = {
            "rcd1": [retr.search(q) for q in rcd1],
            "fuse(a+u,rcd1)": [retr.search_multi([a, r]) for a, r in zip(au, rcd1)],
            "rcd1 + last agent turn": [retr.search(f"{r} {a}") for r, a in zip(rcd1, last_agent)],
            "rcd1 + caller turn": [retr.search(f"{r} {c['messages'][-1]['content']}") for r, c in zip(rcd1, cases)],
            "fuse(a+u,rcd1,rcd1+agent)": [retr.search_multi([a, r, f"{r} {ag}"]) for a, r, ag in zip(au, rcd1, last_agent)],
        }
        out[d] = {n: round(float(np.mean([bool(set(r) & set(c["gold"])) for r, c in zip(rs, cases)])), 3)
                  for n, rs in variants.items()}
        print(d, out[d], flush=True)
    names = list(next(iter(out.values())))
    print("MEAN", {n: round(float(np.mean([out[d][n] for d in out])), 3) for n in names})
    print("MIN ", {n: round(float(np.min([out[d][n] for d in out])), 3) for n in names})
    f = DATA / "query_eval.json"
    allres = json.loads(f.read_text())
    allres["rewrite_combos"] = out
    f.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
