import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from book_ranker.api.main import create_app


def make_doc(book_id, title="Harry Potter", ratings_count=100, joy=0.8, sadness=0.1):
    return Document(
        page_content="A wizard story",
        metadata={
            "book_id": book_id, "title_and_subtitle": title, "authors": "J.K. Rowling",
            "thumbnail": "http://example.com/img.jpg", "simple_categories": "Fiction",
            "ratings_count": ratings_count, "joy": joy, "sadness": sadness,
        },
    )


class FakeRecommender:

    categories = ["All", "Fiction"]
    def search(self, query, category="All", tone="All", k=10):
        return [make_doc("1"), make_doc("2", title="The Hobbit")][:k]

    def explain(self, query, category, tone, docs):
        return "Recommended because it matches your query."


@pytest.fixture
def client():
    with TestClient(create_app(recommender=FakeRecommender())) as c:
        yield c
