"""Build a Chroma vector index"""

import shutil

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document

from book_ranker.config import load_config, resolve
from book_ranker.features.emotion import EMOTION_LABELS
from book_ranker.retrieval.embeddings import get_embeddings


def _str(v) -> str:
    return "" if pd.isna(v) else str(v)

def _float(v) -> float:
    return 0.0 if pd.isna(v) else float(v)

def df_to_documents(books_df) -> list[Document]:
    """Convert each book row into a Document, filling missing metadata values."""
    docs = []
    for _, row in books_df.iterrows():
        meta = {
            "book_id": _str(row["book_id"]),
            "title_and_subtitle": _str(row["title_and_subtitle"]),
            "authors": _str(row["authors"]),
            "thumbnail": _str(row["thumbnail"]),
            "simple_categories": _str(row["simple_categories"]),
            "genres": _str(row.get("genres", "")),
            "publication_year": _float(row.get("publication_year")),
            "average_rating": _float(row["average_rating"]),
            "ratings_count": _float(row["ratings_count"]),
        }
        for label in EMOTION_LABELS:
            meta[label] = _float(row[label])
        docs.append(Document(page_content=_str(row["description"]).strip(), metadata=meta))
    return docs


def build_index(docs: list[Document], retrieval_cfg: dict):


    index_dir = resolve(retrieval_cfg["index_dir"])
    # remove the old index
    if index_dir.exists():
        shutil.rmtree(index_dir)

    # create current index
    index_dir.mkdir(parents=True)
    return Chroma.from_documents(documents=docs, 
                                 embedding=get_embeddings(retrieval_cfg),
                                 ids=[d.metadata["book_id"] for d in docs],
                                 collection_name=retrieval_cfg["collection"],
                                 persist_directory=str(index_dir),)


def load_index(retrieval_cfg: dict):
    index_dir = resolve(retrieval_cfg["index_dir"])
    if not index_dir.exists():
        raise FileNotFoundError(f"No index at {index_dir}. Run `make index` first.")
    return Chroma(collection_name=retrieval_cfg["collection"],
                  embedding_function=get_embeddings(retrieval_cfg),
                  persist_directory=str(index_dir),)


def main():
    cfg = load_config()
    books = pd.read_parquet(resolve(cfg["data"]["processed_path"]))
    docs = df_to_documents(books)
    build_index(docs, cfg["retrieval"])
    print(f"Indexed {len(docs)} books -> {cfg['retrieval']['index_dir']}")

if __name__ == "__main__":
    main()