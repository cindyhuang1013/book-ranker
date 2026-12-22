"""
Download and read Goodreads data from the UCSD Book Graph dataset.
"""
import gzip
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from tqdm import tqdm

BOOK_FIELDS = [
    "book_id", "work_id", "isbn13", "title", "description", "language_code",
    "average_rating", "ratings_count", "num_pages", "publication_year", "image_url", "authors",
]


def download(base_url: str, filename: str, dest_dir: Path) -> Path:
    """Skip existing files and keep incomplete downloads under a .part filename."""
    dest = Path(dest_dir) / filename
    if dest.exists():
        print(f"skip (exists): {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(f"{base_url}/{filename}") as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=filename) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def iter_jsonl(path) -> Iterator[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_books(path, min_ratings: int) -> pd.DataFrame:
    """
    Read 2.36 million book records line by line, keeping books with at least
    min_ratings ratings and a description.
    """
    rows = []
    for b in tqdm(iter_jsonl(path), desc="books", unit=" books", mininterval=2):
        if not (_num(b.get("ratings_count")) >= min_ratings) or not b.get("description"):
            continue
        rows.append({k: b.get(k) for k in BOOK_FIELDS})
    df = pd.DataFrame(rows, columns=BOOK_FIELDS)
    for col in ["average_rating", "ratings_count", "num_pages", "publication_year"]:
        df[col] = df[col].map(_num)
    return df


def load_authors(path, author_ids: set) -> dict[str, str]:
    names = {}
    for a in tqdm(iter_jsonl(path), desc="authors", mininterval=2):
        if a["author_id"] in author_ids:
            names[a["author_id"]] = a["name"]
    return names


def load_genres(path, book_ids: set) -> dict[str, dict]:
    genres = {}
    for g in tqdm(iter_jsonl(path), desc="genres", mininterval=2):
        if g["book_id"] in book_ids:
            genres[g["book_id"]] = g["genres"]
    return genres


def load_reviews(path, book_ids: set, per_book: int = 5, max_chars: int = 1000) -> dict:
    """
    Collect up to per_book reviews for each requested book ID.
    Skip reviews shorter than 50 characters and truncate each retained review to max_chars. 
    """
    out: dict[str, list[str]] = {}
    for r in tqdm(iter_jsonl(path), desc="reviews", mininterval=2):
        bid = r.get("book_id")
        if bid not in book_ids or len(out.get(bid, [])) >= per_book:
            continue
        text = (r.get("review_text") or "").strip()
        if len(text) >= 50:
            out.setdefault(bid, []).append(text[:max_chars])
    return out


def main():
    from book_ranker.config import load_config, resolve

    cfg = load_config()
    data_config = cfg["data"]
    raw_dir = resolve(data_config["raw_dir"])

    wanted = ["books", "authors", "genres"]
    if cfg["features"]["emotion_source"] == "reviews":
        wanted.append("reviews")
    for key in wanted:
        download(data_config["base_url"], data_config["files"][key], raw_dir)


if __name__ == "__main__":
    main()