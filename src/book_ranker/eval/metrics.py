import math


def rank_of(ranked_ids: list[str], target: str) -> int | None:
    """Return the target's 1-based rank, or None if it is absent."""
    for i, x in enumerate(ranked_ids, start=1):
        if x == target:
            return i
    return None


def hit_at_k(ranked_ids: list[str], target: str, k: int) -> float:
    return 1.0 if target in ranked_ids[:k] else 0.0


def reciprocal_rank(ranked_ids: list[str], target: str) -> float:
    """Return the inverse of the target's rank, or 0.0 if it is missing."""
    r = rank_of(ranked_ids, target)
    return 0.0 if r is None else 1.0 / r


def calculate_dcg(gains: list[float]) -> float:
    """Sum relevance gains, giving more weight to earlier results."""
    return sum(
        (2**g - 1) / math.log2(rank + 1)
        for rank, g in enumerate(gains, start=1)
    )


def ndcg_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int) -> float:
    gains = [relevance.get(x, 0.0) for x in ranked_ids[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = calculate_dcg(ideal)
    return 0.0 if idcg == 0 else calculate_dcg(gains) / idcg


# ---- Metrics for queries with multiple relevant books ----

def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    """Return the fraction of relevant books retrieved in the top k results."""
    if not relevant:
        return float("nan")
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)


def mrr(ranked_ids: list[str], relevant: set[str]) -> float:
    """Return the reciprocal rank of the first relevant book for one query."""
    if not relevant:
        return float("nan")
    for i, x in enumerate(ranked_ids, start=1):
        if x in relevant:
            return 1.0 / i
    return 0.0