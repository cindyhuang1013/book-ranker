"""
Stage 1 retrieval: combine dense and BM25 results with RRF.
"""


from dataclasses import dataclass

import numpy as np
from langchain_core.documents import Document


@dataclass
class Candidate:
    book_id: str
    doc: Document
    dense: float              # Cosine similarity to the query
    bm25: float               # BM25 score
    dense_rank: int | None    # Rank in the dense results, or None if not retrieved
    bm25_rank: int | None     # Rank in the BM25 results, or None if not retrieved
    rrf: float


def rrf(rank_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    scores = {}
    for ranked in rank_lists:
        for rank, book_id in enumerate(ranked, start=1):
            scores[book_id] = scores.get(book_id, 0.0) + 1.0 / (k + rank)
    return scores


def fetch(vectorstore, ids: list[str]) -> dict[str, tuple[Document, np.ndarray]]:
    """Fetch book texts, metadata, and embeddings from Chroma by book ID."""
    res = vectorstore.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    books_by_id = {}
    for book_id, text, metadata, embedding in zip(res["ids"],res["documents"],res["metadatas"],
                                                  res["embeddings"],strict=True):
        document = Document(page_content=text or "",metadata=dict(metadata or {}))
        books_by_id[book_id] = (document, np.asarray(embedding))
    return books_by_id


def hybrid_candidates(
    vectorstore, bm25, query: str, dense_k: int = 100, bm25_k: int = 100,
    category: str | None = "All", rrf_k: int = 60,
) -> list[Candidate]:
    """Return candidate books sorted by descending RRF score."""
    query_emb = np.asarray(vectorstore.embeddings.embed_query(query))
    category_filter = None if category in (None, "All") else {"simple_categories": category}

    # Retrieve the top dense matches from Chroma.
    dense_hits = vectorstore.similarity_search_by_vector_with_relevance_scores(
        query_emb.tolist(), k=dense_k, filter=category_filter
    )
    dense_ids = [d.metadata["book_id"] for d, _ in dense_hits]

    # Retrieve the top BM25 matches and retain the scores for all books.
    bm25_hits, bm25_all = bm25.search(query, bm25_k, category)
    bm25_ids = [b for b, _ in bm25_hits]

    # Merge both ranked lists by book ID and sort by RRF score.
    fused = rrf([dense_ids, bm25_ids], rrf_k)
    order = sorted(fused, key=fused.get, reverse=True)
    if not order:
        return []

    # Fetch the candidate books and record their ranks
    docs = fetch(vectorstore, order)
    dense_rank = {b: r for r, b in enumerate(dense_ids, start=1)}
    bm25_rank = {b: r for r, b in enumerate(bm25_ids, start=1)}

    # Build candidates in RRF order
    cands = []
    for b in order:
        if b not in docs:
            continue
        doc, emb = docs[b]
        cands.append(Candidate(
            book_id=b, doc=doc,
            # Dot product equals cosine similarity for unit vectors
            dense=float(np.dot(emb, query_emb)),  
            bm25=bm25.score_of(bm25_all, b),
            dense_rank=dense_rank.get(b),
            bm25_rank=bm25_rank.get(b),
            rrf=fused[b],
        ))

    return cands





