import math

import pytest

from book_ranker.eval.metrics import hit_at_k, ndcg_at_k, rank_of, reciprocal_rank

RANKED = ["a", "b", "c", "d"]


def test_rank_and_hit():
    assert rank_of(RANKED, "c") == 3
    assert rank_of(RANKED, "z") is None
    assert hit_at_k(RANKED, "c", 3) == 1.0
    assert hit_at_k(RANKED, "c", 2) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, "b") == 0.5
    assert reciprocal_rank(RANKED, "z") == 0.0


def test_ndcg_perfect_and_single_target():
    assert ndcg_at_k(RANKED, {"a": 1.0}, 3) == 1.0
    assert ndcg_at_k(RANKED, {"c": 1.0}, 3) == pytest.approx(0.5)
    assert ndcg_at_k(RANKED, {"d": 1.0}, 3) == 0.0


def test_ndcg_graded():
    rel = {"a": 1.0, "b": 3.0}
    expected = (1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, rel, 2) == pytest.approx(expected)
