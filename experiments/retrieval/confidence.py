"""Can retrieval confidence tell a hit from a miss? (for confidence-gated injection)

For each KB-needing turn: query = rcd1 rewrite + caller turn (the Duet default), top-1
dense cosine of the results, and whether a gold chunk is in the top 3. Reports AUC and,
per threshold, the share of turns that would still get knowledge and how many misses
the threshold would keep out.

    PYTHONPATH=.:experiments/retrieval uv run python experiments/retrieval/confidence.py
"""
import json

import numpy as np

from domains import DATA, DOMAINS
from query_eval import Retriever, embed, kbtrigger, load


def main():
    kb = kbtrigger()
    sims, hits, dom = [], [], []
    for d in DOMAINS:
        retr = Retriever(d)
        for c in [c for c in load(d) if c["need_kb"] and c["gen_need_kb"] and c["gold"]]:
            q = f"{kb.rewrite(c['messages'])} {c['messages'][-1]['content']}"
            qv = embed([q])[0]
            sims.append(float(np.max(retr.vecs @ (qv / np.linalg.norm(qv)))))
            hits.append(bool(set(retr.search(q)) & set(c["gold"])))
            dom.append(d)
    sims, hits = np.array(sims), np.array(hits)
    order = np.argsort(sims)
    ranks = np.empty(len(sims)); ranks[order] = np.arange(1, len(sims) + 1)
    auc = (ranks[hits].sum() - hits.sum() * (hits.sum() + 1) / 2) / (hits.sum() * (~hits).sum())
    print(f"n={len(sims)} hit rate {hits.mean():.3f}  AUC(sim separates hit/miss) = {auc:.3f}")
    print(f"mean top-1 sim: hits {sims[hits].mean():.3f}  misses {sims[~hits].mean():.3f}")
    rows = []
    for t in np.round(np.quantile(sims, [0.05, 0.1, 0.2, 0.3]), 3):
        keep = sims >= t
        rows.append({"threshold": float(t), "turns_with_knowledge": round(float(keep.mean()), 3),
                     "misses_kept_out": round(float((~hits & ~keep).sum() / max(1, (~hits).sum())), 3),
                     "hits_lost": round(float((hits & ~keep).sum() / max(1, hits.sum())), 3)})
        print(rows[-1])
    f = DATA / "query_eval.json"
    allres = json.loads(f.read_text())
    allres["confidence"] = {"auc": round(float(auc), 3), "thresholds": rows}
    f.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
