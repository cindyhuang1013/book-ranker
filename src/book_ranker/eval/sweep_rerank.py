"""
Latency vs. quality sweep for the cross-encoder, on the dev split.

For each (rerank_top_n, ce_max_chars) pair, rerank the RRF candidates and record
NDCG@10 and the p95 time spent in the cross-encoder. Retrieval runs once per query,
since it does not depend on these two settings.

Run on CPU to get CPU numbers:
    BOOK_RANKER_DEVICE=cpu make sweep
"""

import itertools
import time

import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

from book_ranker.config import load_config
from book_ranker.eval.dataset import load_eval_set
from book_ranker.eval.metrics import ndcg_at_k
from book_ranker.ranking.scoring import rank_by

TOP_N = [25, 50, 100, 150]
MAX_CHARS = [300, 500, 1000]


def main():
    load_dotenv()
    from book_ranker.service import build_recommender

    cfg = load_config()
    dev = load_eval_set(cfg, "dev")
    if not dev:
        raise SystemExit("No dev queries. Run `make eval-set` first.")

    rec = build_recommender(cfg)
    k = cfg["eval"]["k"]
    current = (cfg["ranking"].get("rerank_top_n"), cfg["ranking"].get("ce_max_chars"))
    # Report where the cross-encoder actually lives (it is the part being timed).
    ce = rec.cross_encoder.model
    inner = getattr(ce, "model", None)
    ce_device = (
        getattr(ce, "device", None)
        or getattr(ce, "_target_device", None)
        or getattr(inner, "device", "?")
    )
    print(f"dev: {len(dev)} queries, cross-encoder on {ce_device}\n", flush=True)

    # Stage 1 once per query, keeping the largest candidate list we need.
    cached, retrieval_ms = [], []
    for q in tqdm(dev, desc="retrieval"):
        t0 = time.perf_counter()
        cands = rec.candidates(q.query, truncate=False)[: max(TOP_N)]
        retrieval_ms.append((time.perf_counter() - t0) * 1000)
        cached.append((q, cands))
    print(f"retrieval p95 = {np.percentile(retrieval_ms, 95):.0f} ms (same for every row)\n")

    # Warm up the cross-encoder so the first config is not penalised.
    rec.ce_scores(dev[0].query, cached[0][1][:10])

    configs = list(itertools.product(TOP_N, MAX_CHARS))
    rows = []
    for i, (top_n, max_chars) in enumerate(configs, 1):
        rec.cross_encoder.max_chars = max_chars
        scores, ce_ms = [], []
        desc = f"[{i}/{len(configs)}] top_n={top_n} max_chars={max_chars}"
        for q, cands in tqdm(cached, desc=desc, leave=False):
            cands = cands[:top_n]
            t0 = time.perf_counter()
            ce = rec.ce_scores(q.query, cands)
            ce_ms.append((time.perf_counter() - t0) * 1000)
            ranked = [c.book_id for c, _ in rank_by(cands, ce)]
            scores.append(ndcg_at_k(ranked, q.qrels, k))
        row = (top_n, max_chars, float(np.mean(scores)), float(np.percentile(ce_ms, 95)))
        rows.append(row)
        tqdm.write(f"{desc}: ndcg@{k}={row[2]:.4f}, cross-encoder p95={row[3]:.0f} ms")

    print(f"\ntop_n  max_chars  ndcg@{k}   cross-encoder p95")
    for top_n, max_chars, ndcg, p95 in rows:
        mark = "  <- current" if (top_n, max_chars) == current else ""
        print(f"{top_n:>5}  {max_chars:>9}  {ndcg:.4f}   {p95:>8.0f} ms{mark}")
    print("\nPick the fastest row whose NDCG is close to the current one,")
    print("then update the ranking section in configs/config.yaml.")


if __name__ == "__main__":
    main()
