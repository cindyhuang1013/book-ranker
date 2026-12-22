"""
Use genre vote counts from Goodreads reader shelves to assign genres.
This replaces the BART zero-shot classifier in features/category.py.
"""
import pandas as pd

GENRE_NAMES = {
    "children": "Children",
    "comics, graphic": "Comics/Graphic Novels",
    "fantasy, paranormal": "Fantasy/Paranormal",
    "fiction": "Fiction",
    "history, historical fiction, biography": "History/Biography",
    "mystery, thriller, crime": "Mystery/Thriller",
    "non-fiction": "Nonfiction",
    "poetry": "Poetry",
    "romance": "Romance",
    "young-adult": "Young Adult",
}
BROAD = {"fiction", "non-fiction"}


def _name(key: str) -> str:
    return GENRE_NAMES.get(key, key.title())


def primary_genre(genres: dict | None, specific_ratio: float = 0.3) -> str:
    """
    Prefer the most-voted specific genre if its vote count reaches
    specific_ratio times the highest vote count overall. Otherwise, use
    the most-voted genre overall.

    For example, Fantasy can take precedence over Fiction if it has at
    least 30% as many votes when specific_ratio is 0.3.
    """
    if not genres:
        return "Other"
    top_all = max(genres, key=genres.get)
    specific = {g: c for g, c in genres.items() if g not in BROAD}
    if specific:
        top_specific = max(specific, key=specific.get)
        if specific[top_specific] >= specific_ratio * genres[top_all]:
            return _name(top_specific)
    return _name(top_all)


def genre_list(genres: dict | None, min_share: float = 0.1) -> str:
    """
    Keep genres with at least min_share of the total votes.
    Join their names with "|" for storage as a single Chroma metadata string.
    """
    if not genres:
        return ""
    total = sum(genres.values())
    keep = [g for g, c in genres.items() if c >= min_share * total]
    keep.sort(key=lambda g: -genres[g])
    return "|".join(_name(g) for g in keep)


def add_genres(books: pd.DataFrame, genres_by_book: dict, specific_ratio: float = 0.3):
    books = books.copy()
    g = books["book_id"].map(genres_by_book.get)
    # Use the existing simple_categories column for the primary genre.
    books["simple_categories"] = g.map(lambda x: primary_genre(x, specific_ratio))
    books["genres"] = g.map(genre_list)
    return books