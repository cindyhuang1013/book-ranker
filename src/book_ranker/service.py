"""
Provide a shared Recommender for the API and offline evaluation.
It handles candidate retrieval, reranking, and optional explanations.

Stage 1: Combine dense and BM25 results using RRF, then keep the top
rerank_top_n books.
Stage 2: Score candidates with a cross-encoder, add popularity and tone
boosts, and return the top k books.
"""

from dataclasses import dataclass

import pandas as pd

from book_ranker.config import load_config, resolve
from book_ranker.ranking.scoring import final_scores, rank_by
from book_ranker.retrieval.hybrid import hybrid_candidates

TONES = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

@dataclass
class Recommender:
    vectorstore: object
    bm25: object
    cfg: dict
    categories: list[str]
    cross_encoder: object = None
    _llm: object = None
    _prompt: object = None

    # ---- Stage 1 ----
    def candidates(self, query: str, category: str = "All", truncate: bool = True):
        r = self.cfg["retrieval"]
        cands = hybrid_candidates(
            self.vectorstore, self.bm25, query,
            dense_k=r["dense_top_k"], bm25_k=r["bm25_top_k"], category=category, rrf_k=r["rrf_k"],
        )
        return cands[: self.cfg["ranking"]["rerank_top_n"]] if truncate else cands

    # ---- Stage 2 ----
    def ce_scores(self, query: str, cands):
        return self.cross_encoder.score(query, [c.doc for c in cands])

    def rank(self, query: str, cands, tone: str = "All", ce_scores=None):
        """Return [(candidate, score)]"""
        if not cands:
            return []
        if ce_scores is None:
            ce_scores = self.ce_scores(query, cands)
        return rank_by(cands, final_scores(cands, ce_scores, tone, **self.cfg["scoring"]))

    def search(self, query: str, category: str = "All", tone: str = "All", k: int | None = None):
        k = k or self.cfg["ranking"]["final_top_k"]
        docs = []
        for cand, score in self.rank(query, self.candidates(query, category), tone)[:k]:
            cand.doc.metadata["score"] = round(score, 4)
            docs.append(cand.doc)
        return docs

    def explain(self, query: str, category: str, tone: str, docs) -> str:
        from book_ranker.explain.llm import build_llm, build_prompt, generate_explanation

        explain_cfg = self.cfg["explain"]
        if self._llm is None:  # Build the LLM only when an explanation is requested
            self._llm = build_llm(explain_cfg)
            self._prompt = build_prompt()
        return generate_explanation(
            self._llm, self._prompt, query, category, tone, docs, explain_cfg["max_chars"]
        )


def build_recommender(cfg: dict | None = None):
    from book_ranker.ranking.cross_encoder import CrossEncoderScorer
    from book_ranker.retrieval.bm25 import BM25Index
    from book_ranker.retrieval.dense import load_index

    cfg = cfg or load_config()
    ranking = cfg["ranking"]
    books = pd.read_parquet(resolve(cfg["data"]["processed_path"]), columns=["simple_categories"])
    categories = ["All"] + sorted(books["simple_categories"].dropna().unique().tolist())

    ce = CrossEncoderScorer(
        ranking["cross_encoder_model"], ranking["ce_max_chars"], ranking["ce_batch_size"]
    )
    return Recommender(
        vectorstore=load_index(cfg["retrieval"]),
        bm25=BM25Index.load(resolve(cfg["retrieval"]["bm25_path"])),
        cfg=cfg, categories=categories, cross_encoder=ce,
    )