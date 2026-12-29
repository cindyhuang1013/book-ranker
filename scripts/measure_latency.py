"""
Measure end-to-end latency of the running API: HTTP + retrieval + reranking + JSON,
without the LLM explanation. Start the server first, e.g.

    BOOK_RANKER_DEVICE=cpu make serve
    python scripts/measure_latency.py
"""

import argparse
import time

import httpx
import numpy as np
import pandas as pd

from book_ranker.config import load_config, resolve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--split", default="test")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config()
    queries = pd.read_csv(resolve(cfg["eval_set"]["queries_path"]))
    queries = queries[queries["split"] == args.split]["query"].tolist()

    times = []
    with httpx.Client(base_url=args.url, timeout=120) as client:
        client.get("/health").raise_for_status()
        for q in queries[: args.warmup]:  # not timed: model and cache warm-up
            client.post("/search", json={"query": q, "explain": False})
        for q in queries:
            t0 = time.perf_counter()
            r = client.post("/search", json={"query": q, "explain": False})
            r.raise_for_status()
            times.append((time.perf_counter() - t0) * 1000)

    p50, p95 = np.percentile(times, [50, 95])
    print(f"{args.split}: n={len(times)}  p50={p50:.0f} ms  p95={p95:.0f} ms")
    rk = cfg["ranking"]
    print(f"config: rerank_top_n={rk['rerank_top_n']}  ce_max_chars={rk['ce_max_chars']}")


if __name__ == "__main__":
    main()
