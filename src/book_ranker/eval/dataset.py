from dataclasses import dataclass, field

import pandas as pd

from book_ranker.config import resolve


@dataclass
class EvalQuery:
    qid: str
    query: str
    tone: str = "All"
    split: str = "test"
    qrels: dict[str, float] = field(default_factory=dict)
    seed_book_id: str = ""         

    def relevant(self, min_grade: float = 2) -> set[str]:
        return {b for b, g in self.qrels.items() if g >= min_grade}


def load_eval_set(cfg: dict, split: str | None = None) -> list[EvalQuery]:
    eval_set = cfg["eval_set"]
    q_path, r_path = resolve(eval_set["queries_path"]), resolve(eval_set["qrels_path"])
    if not (q_path.exists() and r_path.exists()):
        return []
    queries = pd.read_csv(q_path, dtype=str)
    qrels = pd.read_csv(r_path, dtype={"qid": str, "book_id": str, "grade": float})
    by_qid = {
        qid: dict(zip(g["book_id"], g["grade"], strict=True)) for qid, g in qrels.groupby("qid")
    }
    out = [
        EvalQuery(r.qid, r.query, r.tone or "All", r.split, by_qid.get(r.qid, {}), r.seed_book_id)
        for r in queries.fillna("").itertuples(index=False)
    ]

    return [q for q in out if split is None or q.split == split]