
import pytest

pytest.importorskip("langchain_chroma")

from langchain_chroma import Chroma

from book_ranker.retrieval.hybrid import hybrid_candidates
from tests.fakes import HashEmbeddings, book_docs, fake_bm25

pytestmark = pytest.mark.integration


@pytest.fixture
def vectorstore(tmp_path):
    docs = book_docs()
    return Chroma.from_documents(
        documents=docs, embedding=HashEmbeddings(), ids=[d.metadata["book_id"] for d in docs],
        collection_name="test", persist_directory=str(tmp_path / "chroma"),
    )


def test_hybrid_with_real_chroma(vectorstore):
    cands = hybrid_candidates(vectorstore, fake_bm25(book_docs()), "tolkien myth", 3, 3)
    ids = [c.book_id for c in cands]
    assert "6" in ids
    assert all(c.doc.page_content for c in cands)
    assert all(-1.01 <= c.dense <= 1.01 for c in cands)  


def test_category_filter_with_real_chroma(vectorstore):
    cands = hybrid_candidates(
        vectorstore, fake_bm25(book_docs()), "story", 5, 5, category="Fantasy/Paranormal"
    )
    assert cands and {c.doc.metadata["simple_categories"] for c in cands} == {"Fantasy/Paranormal"}
