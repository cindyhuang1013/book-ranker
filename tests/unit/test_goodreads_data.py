import gzip
import json

import pandas as pd
import pytest

from book_ranker.data.clean import attach_author_names, clean_books, clean_text, looks_english
from book_ranker.data.ingest import iter_jsonl, load_books
from book_ranker.data.schemas import validate_books
from book_ranker.features.emotion import EMOTION_LABELS
from book_ranker.features.genre import add_genres, genre_list, primary_genre

DESC = "A sweeping story " * 10  


def raw_book(book_id, work_id="w1", ratings="5000", desc=DESC, lang="eng", isbn13="", **kw):
    return {
        "book_id": book_id, "work_id": work_id, "isbn13": isbn13, "title": f"Book {book_id}",
        "description": desc, "language_code": lang, "average_rating": "4.1",
        "ratings_count": ratings, "num_pages": "", "publication_year": "2001",
        "image_url": "http://img", "authors": [{"author_id": "a1", "role": ""}], **kw,
    }


# ---------- ingest ----------

def test_load_books_streams_and_filters(tmp_path):
    path = tmp_path / "books.json.gz"
    with gzip.open(path, "wt") as f:
        for b in [raw_book("1"), raw_book("2", ratings="10"),
                  raw_book("3", desc=""), raw_book("4", ratings="")]:
            f.write(json.dumps(b) + "\n")

    df = load_books(path, min_ratings=1000)
    assert list(df["book_id"]) == ["1"]  
    assert df["ratings_count"].iloc[0] == 5000.0  # str to int


def test_iter_jsonl_plain_file(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert [r["a"] for r in iter_jsonl(p)] == [1, 2]


# ---------- clean ----------

def test_clean_text():
    assert clean_text("Tom &amp; Jerry<br/>are   <b>back</b>") == "Tom & Jerry are back"


def test_looks_english():
    assert looks_english("A story about dragons")
    assert not looks_english("源氏物語の真骨頂、宮田切り絵")


def _df(rows):
    df = pd.DataFrame(rows)
    for c in ["average_rating", "ratings_count", "publication_year"]:
        df[c] = df[c].astype(float)
    return df


def test_clean_books_keeps_most_rated_edition_per_work():
    df = _df([
        raw_book("1", "w1", "2000"), raw_book("2", "w1", "9000"), raw_book("3", "w2", "3000"),
    ])
    out = clean_books(df, min_words=25)
    assert set(out["book_id"]) == {"2", "3"}


def test_clean_books_filters_language_and_short_description():
    df = _df([raw_book("1", "w1"), raw_book("2", "w2", lang="spa"),
              raw_book("3", "w3", desc="too short")])
    assert list(clean_books(df)["book_id"]) == ["1"]


def test_attach_author_names_uses_main_authors():
    df = pd.DataFrame({"authors": [[{"author_id": "a1", "role": ""},
                                    {"author_id": "a2", "role": "Illustrator"}]]})
    out = attach_author_names(df, {"a1": "Ann", "a2": "Bob"})
    assert out["authors"].iloc[0] == "Ann"


# ---------- genre ----------

@pytest.mark.parametrize("genres, expected", [
    ({"fiction": 100, "fantasy, paranormal": 60}, "Fantasy/Paranormal"),
    ({"fiction": 100, "romance": 5}, "Fiction"),  
    ({"non-fiction": 50, "history, historical fiction, biography": 40}, "History/Biography"),
    ({"poetry": 10}, "Poetry"),
    (None, "Other"),
])
def test_primary_genre(genres, expected):
    assert primary_genre(genres, specific_ratio=0.3) == expected


def test_genre_list_and_add_genres():
    g = {"fiction": 80, "romance": 15, "poetry": 5}
    assert genre_list(g, min_share=0.1) == "Fiction|Romance"
    out = add_genres(pd.DataFrame({"book_id": ["1", "2"]}), {"1": g})
    assert list(out["simple_categories"]) == ["Fiction", "Other"]


# ---------- schema ----------

def _valid_books():
    return pd.DataFrame({
        "book_id": ["1", "2"], "work_id": ["w1", "w2"], "title_and_subtitle": ["A", "B"],
        "authors": ["x", "y"], "description": [DESC, DESC], "thumbnail": ["", ""],
        "average_rating": [4.0, 3.5], "ratings_count": [10, 20],
        "simple_categories": ["Fiction", "Poetry"],
        **{label: [0.1, 0.2] for label in EMOTION_LABELS},
    })


def test_schema_accepts_valid_books():
    validate_books(_valid_books())


def test_schema_rejects_bad_data():
    bad = _valid_books()
    bad.loc[0, "joy"] = 1.5
    bad.loc[1, "book_id"] = "1"
    with pytest.raises(Exception, match="joy|book_id"):
        validate_books(bad)
