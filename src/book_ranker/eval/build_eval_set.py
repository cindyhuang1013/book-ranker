import json
import math
import random
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from tqdm import tqdm

from book_ranker.config import load_config, resolve

Tone = Literal["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]


GEN_PROMPT = """You help build a test set for a book search engine.
Below is a book. Write ONE search query a reader might type when looking for a book like this.

Rules:
- Describe what they want: themes, setting, mood, kind of story. 8 to 25 words.
- Do NOT mention the title, author, series name, or character names.
- Sound like a real person, e.g.
  "a cozy mystery in a small English village with a clever elderly detective".

Also pick the tone the reader would select: All, Happy, Surprising, Angry, Suspenseful, or Sad.
Use All if the query has no particular mood.

Title: {title}
Genre: {genre}
Description: {description}"""


JUDGE_PROMPT = """You are grading results for a book search engine.

Query: "{query}"

Grade how well each book matches the query, using only its title and description:
3 = excellent: exactly the kind of book the query asks for
2 = good: clearly relevant, matches most of the request
1 = weak: related topic or genre, but misses key parts of the request
0 = not relevant

Judge relevance only. Do not reward popularity, fame, or writing quality.

Books:
{books}

Return a grade for every book id."""


class GeneratedQuery(BaseModel):
    query: str
    tone: Tone = "All"


class Grade(BaseModel):
    id: int
    grade: int = Field(ge=0, le=3)


class Grades(BaseModel):
    grades: list[Grade]




def load_progress(path) -> dict[str, dict]:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record:
            done[record["qid"]] = record
    return done


# 1. Select sample seed books.
def sample_seed_books(books: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    per_genre = math.ceil(n / books["simple_categories"].nunique())
    sampled = pd.concat([
        g.sample(min(per_genre, len(g)), random_state=seed)
        for _, g in books.groupby("simple_categories")
    ])
    return sampled.sample(min(n, len(sampled)), random_state=seed).reset_index(drop=True)

def invoke_with_retry(llm, prompt: str, retries: int = 2):
    """
    Small local models sometimes return malformed JSON. Retrying usually works.
    If every attempt fails, raise the last error.
    """
    for attempt in range(retries + 1):
        try:
            return llm.invoke(prompt)
        except Exception:
            if attempt == retries:
                raise

# 3. Build the pool: combine the top k results from each of the four search methods
#    and remove duplicates.
def build_pool(rec, query: str, depth: int) -> list:
    cands_all = rec.candidates(query, truncate=False)
    cands = cands_all[: rec.cfg["ranking"]["rerank_top_n"]]
    ce = rec.ce_scores(query, cands)
    orders = [
        sorted((c for c in cands_all if c.dense_rank), key=lambda c: c.dense_rank)[:depth],
        sorted((c for c in cands_all if c.bm25_rank), key=lambda c: c.bm25_rank)[:depth],
        cands_all[:depth],
        [cands[i] for i in sorted(range(len(cands)), key=lambda i: -ce[i])[:depth]],
    ]
    pool, seen = [], set()
    for order in orders:
        for c in order:
            if c.book_id not in seen:
                seen.add(c.book_id)
                pool.append(c)
    return pool


# 4. Ask the LLM to grade each candidate book's relevance to the query from 0 to 3.
def judge_pool(judge, query: str, pool: list, batch: int, retries: int = 2) -> dict[str, int]:
    grades: dict[str, int] = {}  # book_id -> grade
    for start in range(0, len(pool), batch):
        chunk = pool[start : start + batch]
        listing = "\n".join(
            f"[{i}] {c.doc.metadata.get('title_and_subtitle', '')} — {c.doc.page_content[:600]}"
            for i, c in enumerate(chunk, start=1)
        )
        prompt = JUDGE_PROMPT.format(query=query, books=listing)
        result = invoke_with_retry(judge, prompt, retries)
        by_id = {g.id: g.grade for g in result.grades}
        for i, c in enumerate(chunk, start=1):
            grades[c.book_id] = int(by_id.get(i, 0))  # Treat books the LLM skipped as 0
    return grades


# 5. Split the dataset by query into dev for tuning and test for reporting results.
def write_outputs(records: list[dict], es: dict):
    qids = sorted(r["qid"] for r in records)
    random.Random(es["seed"]).shuffle(qids)
    n_dev = int(len(qids) * es["dev_fraction"])
    split = {q: ("dev" if i < n_dev else "test") for i, q in enumerate(qids)}

    queries = pd.DataFrame([
        {"qid": r["qid"], "query": r["query"], "tone": r["tone"],
         "seed_book_id": r["seed_book_id"], "split": split[r["qid"]]}
        for r in records
    ]).sort_values("qid")
    qrels = pd.DataFrame([
        {"qid": r["qid"], "book_id": b, "grade": g} for r in records for b, g in r["grades"].items()
    ]).sort_values(["qid", "grade"], ascending=[True, False])

    queries_path = resolve(es["queries_path"])
    queries_path.parent.mkdir(parents=True, exist_ok=True)  
    queries.to_csv(queries_path, index=False)
    qrels.to_csv(resolve(es["qrels_path"]), index=False)
    print(f"Saved {len(queries)} queries ({n_dev} dev / {len(queries) - n_dev} test), "
          f"{len(qrels)} judgments")
    print(qrels["grade"].value_counts().sort_index().to_string())


def main():
    load_dotenv()
    from book_ranker.explain.llm import build_llm
    from book_ranker.service import build_recommender

    cfg = load_config()
    eval_set = cfg["eval_set"]
    books = pd.read_parquet(resolve(cfg["data"]["processed_path"]))
    rec = build_recommender(cfg)

    # Query generation needs some variety (0.7); grading needs consistency (0).
    generator = build_llm(eval_set, temperature=0.7).with_structured_output(GeneratedQuery)
    judge = build_llm(eval_set, temperature=0.0).with_structured_output(Grades)
    retries = eval_set.get("max_retries", 2)

    progress_path = resolve(eval_set["progress_path"])
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_progress(progress_path)

    # 1. Select sample seed books.
    seeds = sample_seed_books(books, eval_set["n_queries"], eval_set["seed"])
    skipped = []

    with open(progress_path, "a", encoding="utf-8") as log:
        for i, book in enumerate(tqdm(seeds.itertuples(index=False), total=len(seeds))):
            qid = f"q{i:04d}"
            if qid in done:
                continue

            prompt = GEN_PROMPT.format(
                title=book.title_and_subtitle, genre=book.simple_categories,
                description=book.description[:1200],
            )
            try:
                # 2. Ask the LLM to generate a search query from the seed book.
                gen_query = invoke_with_retry(generator, prompt, retries)

                # 3. Build the pool from the four search methods.
                pool = build_pool(rec, gen_query.query, eval_set["pool_depth"])

                # 4. Ask the LLM to grade each candidate book from 0 to 3.
                grades = judge_pool(
                    judge, gen_query.query, pool, eval_set["judge_batch"], retries
                )

            except Exception as e:
                # Skip this query without saving it; the next run will try it again.
                skipped.append(qid)
                tqdm.write(f"skip {qid}: {type(e).__name__}: {e}")
                continue

            grades[str(book.book_id)] = 3  # Treat the seed book as fully relevant

            record = {"qid": qid, "query": gen_query.query, "tone": gen_query.tone,
                      "seed_book_id": str(book.book_id), "grades": grades}
            log.write(json.dumps(record) + "\n")
            log.flush()
            done[qid] = record

    if skipped:
        print(f"Skipped {len(skipped)} queries after retries. Run `make eval-set` again.")

    # 5. Split the dataset by query into dev for tuning and test for reporting results.
    write_outputs(list(done.values()), eval_set)


if __name__ == "__main__":
    main()