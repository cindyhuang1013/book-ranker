import pytest

from book_ranker.retrieval.bm25 import BM25Index, tokenize
from book_ranker.retrieval.hybrid import hybrid_candidates, rrf
from tests.fakes import FakeVectorStore, book_docs, fake_bm25


@pytest.fixture
def docs():
    return book_docs()


# ---------- BM25 ----------

def test_tokenize_drops_stopwords():
    assert tokenize("I want a book about Dragons!") == ["dragons"]


def test_bm25_finds_author_name(docs):
    hits, _ = fake_bm25(docs).search("tolkien", k=3)
    assert hits[0][0] == "6"


def test_bm25_category_filter(docs):
    hits, _ = fake_bm25(docs).search("wizard magic", k=5, category="Mystery/Thriller")
    assert hits == []  


def test_bm25_save_load(docs, tmp_path):
    index = fake_bm25(docs)
    index.save(tmp_path / "bm25.pkl")
    loaded = BM25Index.load(tmp_path / "bm25.pkl")
    assert loaded.search("dragon", 1)[0] == index.search("dragon", 1)[0]


def test_bm25_load_missing_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make index"):
        BM25Index.load(tmp_path / "nope.pkl")


# ---------- RRF ----------

def test_rrf_rewards_items_in_both_lists():
    scores = rrf([["a", "b", "c"], ["b", "d"]], k=60)
    assert max(scores, key=scores.get) == "b"
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


# ---------- hybrid ----------

def test_hybrid_fills_missing_scores(docs):
    cands = hybrid_candidates(
        FakeVectorStore(docs), fake_bm25(docs), "tolkien myth", dense_k=2, bm25_k=2
    )
    assert cands, "should return candidates"
    for c in cands:
        assert isinstance(c.dense, float) and isinstance(c.bm25, float)
        assert c.dense_rank is not None or c.bm25_rank is not None
    only_one_side = [c for c in cands if (c.dense_rank is None) != (c.bm25_rank is None)]
    assert all(c.dense != 0.0 or c.bm25 != 0.0 for c in only_one_side)


def test_hybrid_sorted_by_rrf(docs):
    cands = hybrid_candidates(FakeVectorStore(docs), fake_bm25(docs), "dragon wizard", 5, 5)
    rrfs = [c.rrf for c in cands]
    assert rrfs == sorted(rrfs, reverse=True)


def test_hybrid_respects_category(docs):
    cands = hybrid_candidates(
        FakeVectorStore(docs), fake_bm25(docs), "a story", 5, 5, category="Nonfiction"
    )
    assert {c.doc.metadata["simple_categories"] for c in cands} == {"Nonfiction"}
