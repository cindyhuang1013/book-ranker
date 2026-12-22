import numpy as np
import pytest

from book_ranker.ranking.cross_encoder import CrossEncoderScorer
from book_ranker.ranking.scoring import final_scores, minmax, rank_by
from book_ranker.retrieval.hybrid import Candidate
from book_ranker.service import Recommender
from tests.fakes import TEST_CFG, FakeVectorStore, WordOverlapCrossEncoder, book_docs, fake_bm25


def cand(doc):
    return Candidate(doc.metadata["book_id"], doc, 0.5, 1.0, 1, 1, 0.01)


@pytest.fixture
def rec():
    docs = book_docs()
    return Recommender(
        vectorstore=FakeVectorStore(docs), bm25=fake_bm25(docs), cfg=TEST_CFG,
        categories=["All"],
        cross_encoder=CrossEncoderScorer("fake", model=WordOverlapCrossEncoder()),
    )


def test_minmax():
    assert list(minmax([2, 4, 6])) == [0.0, 0.5, 1.0]
    assert list(minmax([3, 3])) == [0.0, 0.0]  
    assert minmax([]).size == 0


def test_tone_is_a_boost_not_a_resort():
    happy_relevant, sad_irrelevant = book_docs()[0], book_docs()[3]  # joy 0.7 vs sadness 0.9
    cands = [cand(happy_relevant), cand(sad_irrelevant)]
    scores = final_scores(cands, ce_scores=[10.0, 0.0], tone="Sad", w_pop=0.0, w_tone=0.3)
    assert rank_by(cands, scores)[0][0].book_id == "1"


def test_tone_breaks_ties():
    happy, sad = book_docs()[0], book_docs()[3]
    cands = [cand(happy), cand(sad)]
    scores = final_scores(cands, ce_scores=[5.0, 5.0], tone="Sad", w_pop=0.0, w_tone=0.3)
    assert rank_by(cands, scores)[0][0].book_id == "4"


def test_popularity_boost():
    popular, niche = book_docs()[0], book_docs()[1]  # 90000 vs 500 ratings
    scores = final_scores([cand(niche), cand(popular)], [5.0, 5.0], w_pop=0.1, w_tone=0.0)
    assert scores[1] > scores[0]


def test_cross_encoder_scorer_uses_title_and_description():
    ce = CrossEncoderScorer("fake", max_chars=1000, model=WordOverlapCrossEncoder())
    scores = ce.score("dragon kingdom", book_docs()[:2])
    assert scores[0] > scores[1]
    assert ce.score("x", []).size == 0


def test_recommender_end_to_end(rec):
    docs = rec.search("a dragon in a magical kingdom")
    assert docs[0].metadata["book_id"] == "1"
    assert len(docs) <= TEST_CFG["ranking"]["final_top_k"]
    assert isinstance(docs[0].metadata["score"], float)



def test_recommender_no_results(rec):
    assert rec.search("zzzz qqqq", category="Poetry") == []


def test_scores_are_sorted(rec):
    cands = rec.candidates("wizard school magic")
    ranked = rec.rank("wizard school magic", cands)
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)
    assert np.isfinite(scores).all()
