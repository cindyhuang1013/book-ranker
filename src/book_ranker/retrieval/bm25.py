"""
Stage 1 retrieval: BM25 keyword search.
BM25 complements vector search by matching names, book titles,
and other specific terms such as Tolkien and Sherlock.
"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "book", "books", "but", "by", "for", "from",
    "has", "have", "i", "in", "into", "is", "it", "its", "like", "looking", "me", "my", "of",
    "on", "or", "read", "recommend", "something", "that", "the", "their", "this", "to",
    "want", "was", "with", "would", "you", "about", "can", "some", "story",
}

def book_text(title: str, authors: str, description: str) -> str:
    return f"{title} {str(authors).replace(';', ' ')} {description}"

def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, book_ids, texts, categories):

        from rank_bm25 import BM25Okapi
        self.book_ids = [str(b) for b in book_ids]
        self.categories = np.asarray(list(categories), dtype=object)
        self.position = {b: i for i, b in enumerate(self.book_ids)}
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])


    def scores(self, query: str) -> np.ndarray:
        """Return one BM25 score per book."""
        return self.bm25.get_scores(tokenize(query))
    

    def search(self, query: str, k: int, category: str | None = "All"):
        """
        Return up to k ranked (book_id, score) pairs and the scores for all books.
        """
        all_scores = self.scores(query)
        s = all_scores

        # Exclude books outside the selected category. 
        if category not in (None, "All"): 
            s = np.where(self.categories == category, s, -np.inf)
        
        top = np.argsort(-s)[:k]
        hits = [(self.book_ids[i], float(s[i])) for i in top if s[i] > 0]
        return hits, all_scores


    def score_of(self, all_scores: np.ndarray, book_id: str) -> float:
        """Look up a book's BM25 score."""
        i = self.position.get(book_id)
        return 0.0 if i is None else float(all_scores[i])


    def save(self, path:Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"book_ids": self.book_ids, "categories": self.categories, "bm25": self.bm25}
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod   
    def load(cls, path: Path) -> "BM25Index":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No BM25 index at {path}. Run `make index` first.")
        with open(path, "rb") as f:
            data = pickle.load(f)
        index = cls.__new__(cls)  # rebuild without re-tokenizing every book
        index.book_ids = data["book_ids"]
        index.categories = data["categories"]
        index.position = {b: i for i, b in enumerate(index.book_ids)}
        index.bm25 = data["bm25"]
        return index



def build_bm25(books: pd.DataFrame) -> BM25Index:
    texts = []
    columns = zip(
        books["title_and_subtitle"], books["authors"], books["description"], strict=True
    )
    for t, a, des in columns:
        texts.append(book_text(t, a, des))
    return BM25Index(books["book_id"].astype(str), texts, books["simple_categories"])

def main():
    from book_ranker.config import load_config, resolve
    cfg = load_config()
    books = pd.read_parquet(resolve(cfg["data"]["processed_path"]))
    index = build_bm25(books)
    index.save(resolve(cfg["retrieval"]["bm25_path"]))
    print(f"BM25 indexed {len(books)} books -> {cfg['retrieval']['bm25_path']}")


if __name__ == "__main__":
    main()
