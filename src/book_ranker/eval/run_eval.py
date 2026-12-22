import json
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from book_ranker.config import load_config, resolve
from book_ranker.eval.dataset import EvalQuery, load_eval_set
from book_ranker.eval.gate import config_hash
from book_ranker.eval.metrics import mrr, ndcg_at_k, recall_at_k, reciprocal_rank
from book_ranker.ranking.scoring import final_scores, rank_by

METHODS = ["bm25", "dense", "hybrid_rrf", "hybrid+ce", "hybrid+ce+boost"]

TONE_TO_EMO = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}

def rank_all_methods(rec, q: EvalQuery):
    cfg = rec.cfg

    # Retrieve and time the full set of hybrid candidates.
    t0 = time.perf_counter()
    cands_all = rec.candidates(q.query, truncate=False)
    t_retrieval = (time.perf_counter() - t0) * 1000

    # Score the top RRF candidates with the cross-encoder.
    cands = cands_all[: cfg["ranking"]["rerank_top_n"]]
    t0 = time.perf_counter()
    ce = rec.ce_scores(q.query, cands)
    t_ce = (time.perf_counter() - t0) * 1000

    # Extract book IDs while preserving the ranking order.
    def ids(cs):
        return [c.book_id for c in cs]

    ranked = {
        "bm25": ids(sorted((c for c in cands_all if c.bm25_rank), key=lambda c: c.bm25_rank)),
        "dense": ids(sorted((c for c in cands_all if c.dense_rank), key=lambda c: c.dense_rank)),
        "hybrid_rrf": ids(cands_all),
        "hybrid+ce": ids(c for c, _ in rank_by(cands, ce)),
        "hybrid+ce+boost": ids(
            c for c, _ in rank_by(cands, final_scores(cands, ce, q.tone, **cfg["scoring"]))
        ),
    }
    return ranked, {"retrieval": t_retrieval, "ce": t_ce}, (cands, ce)

    
def score_ranking(ranked: list[str], q: EvalQuery, k: int, recall_k: int) -> dict:
    rel = q.relevant(min_grade=2)
    return {
        f"ndcg@{k}": ndcg_at_k(ranked, q.qrels, k),
        "mrr": mrr(ranked, rel),
        f"recall@{recall_k}": recall_at_k(ranked, rel, recall_k),
        "seed_mrr": reciprocal_rank(ranked, q.seed_book_id) if q.seed_book_id else float("nan"),
    }


def evaluate(rec, queries: list[EvalQuery]) -> tuple[pd.DataFrame, dict]:
    k, recall_k = rec.cfg["eval"]["k"], rec.cfg["eval"]["recall_k"]
    rows, latency = [], {"retrieval": [], "ce": []}
    for q in queries:
        ranked, t, _ = rank_all_methods(rec, q)
        for stage, ms in t.items():
            latency[stage].append(ms)
        for method in METHODS:
            rows.append({"method": method, **score_ranking(ranked[method], q, k, recall_k)})      

    table = pd.DataFrame(rows).groupby("method", sort=False).mean().round(4)
    retrieval, ce = np.array(latency["retrieval"]), np.array(latency["ce"])
    total = retrieval + ce
    table["p95_ms"] = [
        None if m in ("bm25", "dense") else 
        round(float(np.percentile(total if "ce" in m else retrieval, 95)), 1)
        for m in table.index
    ]

    return table, {"n_queries": len(queries)}


def main():
    load_dotenv()
    from book_ranker.service import build_recommender

    cfg = load_config()
    rec = build_recommender(cfg)
    results = {"config_hash": config_hash(cfg), "sets": {}}

    # Load test evaluation set. 
    queries = load_eval_set(cfg, "test")
    if not queries:
        raise SystemExit("No test queries. Run `make eval-set` first.")

    table, info = evaluate(rec, queries)
    print(f"\n## test ({info['n_queries']} queries)\n")
    print(table.to_markdown())
    results["sets"]["test"] = {
        "n_queries": info["n_queries"],
        "methods": json.loads(table.to_json(orient="index")),
    }

    out = resolve(cfg["eval"]["results_path"])
    out.parent.mkdir(parents=True, exist_ok=True)           
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()