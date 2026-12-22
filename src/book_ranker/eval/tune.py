import itertools

import numpy as np
from dotenv import load_dotenv

from book_ranker.config import load_config
from book_ranker.eval.dataset import load_eval_set
from book_ranker.eval.metrics import ndcg_at_k
from book_ranker.eval.run_eval import rank_all_methods
from book_ranker.ranking.scoring import final_scores, rank_by

W_POP = [0.0, 0.05, 0.1, 0.2, 0.3]
W_TONE = [0.0, 0.1, 0.2, 0.3, 0.5]

def grid_search(cached, k: int) -> list[tuple[float, float, float]]:
    results = []
    for w_pop, w_tone in itertools.product(W_POP, W_TONE):
        scores = []
        for q, cands, ce in cached:
            ranked = rank_by(cands, final_scores(cands, ce, q.tone, w_pop, w_tone))
            scores.append(ndcg_at_k([c.book_id for c, _ in ranked], q.qrels, k))
        results.append((float(np.mean(scores)), w_pop, w_tone))
    return sorted(results, reverse=True) 

def main():
    load_dotenv()
    from book_ranker.service import build_recommender

    # Load the development queries.
    cfg = load_config()
    dev = load_eval_set(cfg, "dev")
    if not dev:
        raise SystemExit("No dev queries. Run `make eval-set` first.")

    # Retrieve candidates and compute cross-encoder scores once per query.
    rec = build_recommender(cfg)
    cached = []
    for q in dev:
        _, _, (cands, ce) = rank_all_methods(rec, q)
        cached.append((q, cands, ce))

    # Evaluate the weight combinations and display the five best results.
    k = cfg["eval"]["k"]
    results = grid_search(cached, k)
    current = (cfg["scoring"]["w_pop"], cfg["scoring"]["w_tone"])
    print(f"dev set: {len(dev)} queries, metric = ndcg@{k}\n")
    print("ndcg     w_pop  w_tone")
    for ndcg, wp, wt in results[:5]:
        mark = "  <- current" if (wp, wt) == current else ""
        print(f"{ndcg:.4f}   {wp:<5}  {wt}{mark}")

    # Print the best weights for manual entry in the scoring config.
    best = results[0]
    print(f"\nBest: w_pop={best[1]}, w_tone={best[2]}")
    print("-> Update the scoring section in configs/config.yaml.")
       




if __name__ == "__main__":
    main()
