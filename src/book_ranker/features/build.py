"""
Offline pipeline: read and clean books -> add author names, genres, and emotions,
then validate the data and save it as Parquet.
"""

from book_ranker.config import load_config, resolve
from book_ranker.data.clean import attach_author_names, clean_books
from book_ranker.data.ingest import load_authors, load_books, load_genres, load_reviews
from book_ranker.data.schemas import validate_books
from book_ranker.features.emotion import add_emotions, add_review_emotions
from book_ranker.features.genre import add_genres


def main():
    cfg = load_config()
    d, f = cfg["data"], cfg["features"]
    data_raw_dir = resolve(d["raw_dir"])

    print("1/6 Read books (streaming, takes a few minutes)")
    books = load_books(data_raw_dir / d["files"]["books"], d["min_ratings"])
    print(f"    {len(books)} books with ≥{d['min_ratings']} ratings")

    print("2/6 Clean")
    books = clean_books(books, d["min_description_words"], d["max_books"])
    print(f"    {len(books)} books after cleaning")

    print("3/6 Authors")
    author_ids = set()
    for authors in books["authors"]:
        for a in authors:
            author_ids.add(a["author_id"])
    author_names = load_authors(data_raw_dir / d["files"]["authors"], author_ids)
    books = attach_author_names(books, author_names)

    print("4/6 Genres")
    genres = load_genres(data_raw_dir / d["files"]["genres"], set(books["book_id"]))
    books = add_genres(books, genres, f["genre_specific_ratio"])
    print(books["simple_categories"].value_counts().to_string())

    print(f"5/6 Emotions (source = {f['emotion_source']})")
    if f["emotion_source"] == "reviews":
        reviews = load_reviews(
            data_raw_dir / d["files"]["reviews"], set(books["book_id"]),
            f["reviews_per_book"], f["review_max_chars"],
        )
        books = add_review_emotions(books, reviews, f["emotion_model"])
    else:
        books = add_emotions(books, f["emotion_model"])

    print("6/6 Validate + save")
    books = validate_books(books)
    out = resolve(d["processed_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    books.to_parquet(out, index=False)
    print(f"Saved {len(books)} books -> {out}")


if __name__ == "__main__":
    main()