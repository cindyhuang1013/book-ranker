import hashlib
import re

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from book_ranker.retrieval.bm25 import BM25Index, book_text

DIM = 64

BOOKS = [
    # book_id, title, category, ratings, joy, sadness, description
    ("1", "The Dragon Road", "Fantasy/Paranormal", 90000, 0.7, 0.1,
     "A young farm girl rides a dragon across a magical kingdom to defeat an ancient wizard."),
    ("2", "Wizard School Days", "Fantasy/Paranormal", 500, 0.8, 0.1,
     "Children learn magic spells at a wizard school hidden in the mountains."),
    ("3", "Murder at the Vicarage Lane", "Mystery/Thriller", 40000, 0.1, 0.3,
     "An elderly detective solves a murder in a quiet English village full of secrets."),
    ("4", "The Last Letter Home", "History/Biography", 20000, 0.1, 0.9,
     "A heartbreaking story of a soldier writing letters home during the war."),
    ("5", "Sunny Days Cookbook", "Nonfiction", 3000, 0.9, 0.0,
     "Cheerful recipes for summer picnics and family gatherings."),
    ("6", "Tolkien and the Invention of Myth", "Nonfiction", 800, 0.2, 0.1,
     "A study of how J.R.R. Tolkien built the mythology of Middle-earth."),
]


def book_docs() -> list[Document]:
    return [
        Document(page_content=desc, metadata={
            "book_id": bid, "title_and_subtitle": title, "authors": "Someone", "thumbnail": "",
            "simple_categories": cat, "genres": cat, "ratings_count": float(r),
            "joy": joy, "sadness": sad, "anger": 0.0, "fear": 0.0, "surprise": 0.0,
        })
        for bid, title, cat, r, joy, sad, desc in BOOKS
    ]


def _vec(text: str) -> np.ndarray:
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


class HashEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [_vec(t).tolist() for t in texts]

    def embed_query(self, text):
        return _vec(text).tolist()


class FakeVectorStore:

    def __init__(self, docs: list[Document]):
        self.embeddings = HashEmbeddings()
        self.docs = {d.metadata["book_id"]: d for d in docs}
        self.vecs = {b: _vec(d.page_content) for b, d in self.docs.items()}

    def similarity_search_by_vector_with_relevance_scores(self, embedding, k=4, filter=None):
        q = np.asarray(embedding)
        hits = [
            (d, float(self.vecs[b] @ q)) for b, d in self.docs.items()
            if not filter or d.metadata["simple_categories"] == filter["simple_categories"]
        ]
        return sorted(hits, key=lambda x: -x[1])[:k]

    def get(self, ids, include=None):
        ids = [i for i in ids if i in self.docs]
        return {
            "ids": ids,
            "documents": [self.docs[i].page_content for i in ids],
            "metadatas": [dict(self.docs[i].metadata) for i in ids],
            "embeddings": [self.vecs[i] for i in ids],
        }


def fake_bm25(docs: list[Document]) -> BM25Index:
    texts = [
        book_text(d.metadata["title_and_subtitle"], d.metadata["authors"], d.page_content)
        for d in docs
    ]
    return BM25Index(
        [d.metadata["book_id"] for d in docs],
        texts,
        [d.metadata["simple_categories"] for d in docs],
    )


class WordOverlapCrossEncoder:

    def predict(self, pairs, batch_size=32):
        def words(t):
            return set(re.findall(r"[a-z]+", t.lower()))
        return [len(words(q) & words(t)) for q, t in pairs]


TEST_CFG = {
    "retrieval": {"dense_top_k": 5, "bm25_top_k": 5, "rrf_k": 60},
    "ranking": {"method": "cross_encoder", "rerank_top_n": 6, "final_top_k": 3},
    "scoring": {"w_pop": 0.1, "w_tone": 0.3},
    "eval": {"k": 3, "recall_k": 5},
}



