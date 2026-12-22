import math

import pandas as pd
import pytest

from book_ranker.eval import gate
from book_ranker.eval.build_eval_set import build_pool, sample_seed_books, write_outputs
from book_ranker.eval.dataset import EvalQuery, load_eval_set
from book_ranker.eval.metrics import mrr, recall_at_k
from book_ranker.eval.run_eval import METHODS, evaluate, rank_all_methods
from book_ranker.eval.tune import grid_search
from book_ranker.ranking.cross_encoder import CrossEncoderScorer
from book_ranker.service import Recommender
from tests.fakes import TEST_CFG, FakeVectorStore, WordOverlapCrossEncoder, book_docs, fake_bm25


@pytest.fixture
def rec():
    docs = book_docs()
    return Recommender(
        vectorstore=FakeVectorStore(docs), bm25=fake_bm25(docs), cfg=TEST_CFG,
        categories=["All"],
        cross_encoder=CrossEncoderScorer("fake", model=WordOverlapCrossEncoder()),
    )


QUERY = EvalQuery(
    "q1", "a dragon in a magical kingdom", qrels={"1": 3, "2": 2, "6": 1}, seed_book_id="1"
)

# ---------- metrics ----------

def test_recall_and_mrr_with_graded_relevance():
    rel = QUERY.relevant(min_grade=2)
    assert rel == {"1", "2"}
    assert recall_at_k(["9", "1", "8"], rel, 3) == 0.5
    assert mrr(["9", "2", "1"], rel) == 0.5
    assert math.isnan(mrr(["1"], set()))


# ---------- run_eval ----------

def test_rank_all_methods_returns_every_method(rec):
    ranked, timings, (cands, ce) = rank_all_methods(rec, QUERY)
    assert set(ranked) == set(METHODS)
    assert ranked["hybrid+ce"][0] == "1"
    assert set(timings) == {"retrieval", "ce"}
    assert len(cands) == len(ce)


def test_evaluate_table(rec):
    table, info = evaluate(rec, [QUERY])
    assert list(table.index) == METHODS
    assert {"ndcg@3", "mrr", "recall@5", "seed_mrr", "p95_ms"} <= set(table.columns)
    assert table.loc["hybrid+ce", "seed_mrr"] == 1.0  
    assert pd.isna(table.loc["bm25", "p95_ms"])
    assert info["n_queries"] == 1


def test_grid_search_returns_sorted(rec):
    _, _, (cands, ce) = rank_all_methods(rec, QUERY)
    results = grid_search([(QUERY, cands, ce)], k=3)
    assert results[0][0] >= results[-1][0]
    assert len(results) == 25


# ---------- eval set ----------

def test_build_pool_unique_and_includes_bm25_hits(rec):
    pool = build_pool(rec, "tolkien", depth=2)
    ids = [c.book_id for c in pool]
    assert len(ids) == len(set(ids))
    assert "6" in ids


def test_sample_seed_books_balanced():
    books = pd.DataFrame({"book_id": range(30), "simple_categories": ["A"] * 25 + ["B"] * 5})
    sampled = sample_seed_books(books, n=6, seed=0)
    assert len(sampled) == 6
    assert (sampled["simple_categories"] == "B").sum() == 3


def test_write_outputs_and_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr("book_ranker.eval.build_eval_set.resolve", lambda p: tmp_path / p)
    monkeypatch.setattr("book_ranker.eval.dataset.resolve", lambda p: tmp_path / p)
    es = {"seed": 0, "dev_fraction": 0.5, "queries_path": "q.csv", "qrels_path": "r.csv"}
    records = [
        {"qid": f"q{i}", "query": f"query {i}", "tone": "Sad", "seed_book_id": str(i),
         "grades": {str(i): 3, "99": 0}}
        for i in range(4)
    ]
    write_outputs(records, es)
    cfg = {"eval_set": es}
    dev, test = load_eval_set(cfg, "dev"), load_eval_set(cfg, "test")
    assert len(dev) == 2 and len(test) == 2
    assert {q.qid for q in dev}.isdisjoint({q.qid for q in test})  
    assert dev[0].tone == "Sad" and dev[0].qrels[dev[0].qid[1:]] == 3
    assert dev[0].seed_book_id == dev[0].qid[1:]


# ---------- gate ----------

@pytest.fixture
def gate_cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "resolve", lambda p: tmp_path / p)
    return {
        **TEST_CFG,
        "eval_set": {"queries_path": "q.csv", "qrels_path": "r.csv"},
        "gate": {"method": "hybrid+ce+boost", "metric": "ndcg@10", "max_drop": 0.01},
    }


def results_with(cfg, ndcg):
    return {"config_hash": gate.config_hash(cfg),
            "sets": {"test": {"methods": {"hybrid+ce+boost": {"ndcg@10": ndcg}}}}}


def test_gate_passes(gate_cfg):
    current, baseline = results_with(gate_cfg, 0.50), results_with(gate_cfg, 0.505)
    assert gate.check_gate(current, baseline, gate_cfg) == []


def test_gate_detects_regression(gate_cfg):
    errors = gate.check_gate(results_with(gate_cfg, 0.40), results_with(gate_cfg, 0.50), gate_cfg)
    assert any("regressed" in e for e in errors)


def test_gate_detects_stale_results(gate_cfg):
    results = results_with(gate_cfg, 0.5)
    changed = {**gate_cfg, "scoring": {"w_pop": 0.9, "w_tone": 0.3}}
    assert any("stale" in e for e in gate.check_gate(results, None, changed))


def test_judge_pool_maps_ids_and_defaults_missing_to_zero(rec):
    from book_ranker.eval.build_eval_set import Grade, Grades, judge_pool

    class FakeJudge:
        def __init__(self):
            self.prompts = []

        def invoke(self, prompt):
            self.prompts.append(prompt)
            return Grades(grades=[Grade(id=1, grade=3)])  

    judge = FakeJudge()
    pool = rec.candidates("dragon wizard", truncate=False)[:3]
    grades = judge_pool(judge, "dragon wizard", pool, batch=2)
    assert len(judge.prompts) == 2                      
    assert grades[pool[0].book_id] == 3
    assert grades[pool[1].book_id] == 0                 
    assert grades[pool[2].book_id] == 3         
    assert "Do not reward popularity" in judge.prompts[0]
