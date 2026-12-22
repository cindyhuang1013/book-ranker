"""
Stage 2 final scoring without LambdaMART.

Final score = relevance (cross-encoder score normalized to [0, 1])
            + w_pop * popularity (log1p of the rating count, normalized to [0, 1])
            + w_tone * tone match (applied only when the user selects a tone)
"""
import math

import numpy as np

TONE_TO_EMO = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}

def minmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)



def final_scores(cands, ce_scores, tone: str = "All", w_pop: float = 0.1, w_tone: float = 0.3):
    relevance = minmax(ce_scores)
    popularity = minmax([
        math.log1p(float(c.doc.metadata.get("ratings_count", 0.0) or 0.0))
        for c in cands
    ])
    key = TONE_TO_EMO.get(tone)
    tone_match = (
        np.array([float(c.doc.metadata.get(key, 0.0) or 0.0) for c in cands]) if key else 0.0
    )
    return relevance + w_pop * popularity + w_tone * tone_match


def rank_by(cands, scores) -> list:
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [(cands[i], float(scores[i])) for i in order]

