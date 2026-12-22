import html
import re

import pandas as pd

ENGLISH_CODES = {"", "eng", "en", "en-US", "en-GB", "en-CA"}


def clean_text(text) -> str:
    """Remove HTML tags, decode entities like &amp;, and normalize whitespace."""
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_english(text: str, min_ascii: float = 0.9) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) >= min_ascii


def clean_books(data: pd.DataFrame, min_words: int = 25, max_books: int | None = None):
    """Clean book records, filter by language, and keep one edition per work."""
    books = data.copy()
    books["description"] = books["description"].map(clean_text)
    books["book_id"] = books["book_id"].astype(str)

    # Require an average rating and screen for English
    books = books[
        books["average_rating"].notna()
        & books["language_code"].fillna("").isin(ENGLISH_CODES)
        & books["description"].map(looks_english)
    ]

    # Drop books with descriptions shorter than min_words.
    books = books[books["description"].str.split().str.len() >= min_words].copy()

    # Keep the edition with the most ratings for each work.
    work = books["work_id"].fillna("").astype(str)
    books["work_id"] = work.where(work != "", "book_" + books["book_id"])
    books = books.sort_values("ratings_count", ascending=False).drop_duplicates("work_id")

    if max_books:
        books = books.head(max_books)

    books["title_and_subtitle"] = books["title"].map(clean_text)
    books["thumbnail"] = books["image_url"].fillna("")
    return books.reset_index(drop=True)


def attach_author_names(books: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """
    Convert author records [{"author_id": ..., "role": ...}] to names.
    Multiple authors are joined with semicolons, e.g. "A;B".
    """

    def to_names(authors) -> str:
        authors = list(authors) if authors is not None else []
        main = [a for a in authors if not a.get("role")] or authors 
        return ";".join(names[a["author_id"]] for a in main if a["author_id"] in names)

    books = books.copy()
    books["authors"] = books["authors"].map(to_names)
    return books