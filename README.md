# Book Ranker
 
Describe a book, find it.
 
A semantic book search engine with retrieval-augmented explanations. Describe what you
want to read ("a cozy mystery in a small village with an elderly detective") and it returns
the 10 best-matching books, plus an optional LLM explanation grounded in the results.
 
The catalog is built from ~2.3M Goodreads records ([UCSD Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)),
cleaned, de-duplicated and filtered to 30K widely-read English books. Everything runs
locally (sentence-transformers + Ollama): no API keys, no cost.
 
## Highlights
 
- **Two-stage retrieval:** BM25 + bi-encoder fused with RRF, then cross-encoder reranking.
  Hybrid recall lifts Recall@100 from 0.66 to 0.95.
- **RAG explanations:** a local LLM explains the top results using only their descriptions.
- **LLM-built eval set:** 149 generated queries, pooled candidates graded 0–3 by an LLM judge,
  split into dev (74) and test (75).
- **Evidence-based tuning:** popularity and tone boosts were tuned on dev and checked on test.
  They made no meaningful difference, so the final system uses the cross-encoder alone.
- **CI/CD quality gate:** lint, tests and an NDCG gate on every push; the Docker image is
  published to GHCR only after all checks pass.
 
## Data pipeline
 
~2.3M raw records → English, ≥1,000 ratings, ≥25-word description, one edition per work
→ top 30K by ratings → enriched with authors, shelf-based genres and emotion scores
→ validated with pandera.
 
## How it works
 
```
OFFLINE (build once)
  Goodreads data → clean + add genres & emotions → 30k books (parquet)
  books → bi-encoder (bge-small) → vectors → Chroma
        → BM25 keyword index
  eval set: LLM writes queries → LLM grades results 0–3 → dev / test split
 
ONLINE (FastAPI, per query)
  query ─┬─ bi-encoder search → top 100 ─┐
         └─ BM25 search ──────→ top 100 ─┴─ merge (RRF) → 150 candidates
                                                   │
                         cross-encoder (ms-marco-MiniLM) reranks
                                                   │
                                     top 10 → (optional) LLM explanation
 
CI/CD
  every push / PR:  lint → unit tests → eval gate (NDCG must not drop)
  main branch:      build Docker image → push to GHCR
```
 
1. **Find candidates.** Two searches run in parallel. Keyword search is good at names
   ("Tolkien"); vector search is good at meaning ("a heartbreaking war story").
   Their results are merged.
2. **Rank.** A cross-encoder reads the query and each candidate together and
   scores how well they match.
3. **Explain (optional).** A local LLM writes why these books fit.
 
## Quickstart
 
Requires Python 3.11+ and [Ollama](https://ollama.com).
 
```bash
pip install -e ".[ml,dev]"
ollama pull llama3.2            # for explanations
ollama pull llama3.1:8b         # for building the eval set
 
make download                   # Goodreads data (~2 GB)
make data                       # clean + enrich -> parquet
make index                      # build search indexes
make serve                      # open http://localhost:8000
```
 
### Docker
 
```bash
docker build -t book-ranker .
docker run -p 8000:8000 \
  -v "$(pwd)/data/processed:/app/data/processed:ro" \
  -v "$(pwd)/data/index:/app/data/index" \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  book-ranker
```
 
The image contains the code and models only. Run `make data` and `make index` first,
then mount the results.
 
## Evaluation
 
There's no ready-made answer key for "find me a book like this", so I built one:
 
- Sample books across genres. A local LLM writes a search query for each one,
  without naming the title or author.
- Collect candidates from every search method, then have the LLM grade each one
  0–3 for relevance.
- Split by query: **dev** for tuning, **test** for the numbers below.
 
```bash
make eval-set     # build the eval set (slow: a few hours on a laptop)
make tune         # pick scoring weights on dev
make eval         # compare methods on test
make baseline     # save the results as the CI baseline
```
 
Results on the test split (75 queries):
 
| Method | NDCG@10 | MRR | Recall@100 | Seed MRR | p95 latency |
|---|---|---|---|---|---|
| Keyword (BM25) | 0.478 | 0.798 | 0.656 | 0.332 | – |
| Vectors (bi-encoder, bge-small) | 0.504 | 0.838 | 0.641 | 0.279 | – |
| Hybrid (RRF) | 0.571 | **0.904** | **0.952** | 0.368 | 268 ms |
| **Hybrid + cross-encoder (final)** | **0.597** | 0.895 | 0.893 | 0.453 | 831 ms |
| Hybrid + cross-encoder + boosts* | 0.595 | 0.895 | 0.892 | **0.456** | 831 ms |
 
\* Popularity boost with the weight tuned on dev (`w_pop = 0.05`, `w_tone = 0`).
Turned off in the final config.
 
- **NDCG@10**: how good the top 10 is overall.
- **MRR**: how high the first relevant book ranks.
- **Recall@100**: how many of the relevant books are found in the top 100.
- **Seed MRR**: how high the book the query was written from ranks.
 
**What the numbers show**
 
- **Hybrid retrieval is the biggest win.** Keyword and vector search each find about 65%
  of the relevant books in their top 100. Merged, they find 95%.
- **The cross-encoder improves the ranking** (NDCG@10 +0.027, Seed MRR +0.085),
  at a cost of about 0.5 s of latency.
- **Popularity and tone boosts don't help.** The best weights on dev gained only +0.003
  NDCG@10, and on test the result was flat (−0.002). A larger weight (`w_pop = 0.5`) cost
  −0.037. The final config turns boosts off, and the CI gate checks the cross-encoder ranking.
 
Labels come from a small local LLM, so they're noisy. Treat the numbers as a
comparison between methods, not an absolute score.
 
## Quality checks in CI
 
Every push runs lint, unit tests, and an **eval gate**: the committed results must match
the current config, and NDCG@10 must not drop more than 0.01 below the saved baseline.
This catches changes that quietly make search worse.
 
## Tech
 
FastAPI · ChromaDB · rank-bm25 · sentence-transformers (bge-small, ms-marco cross-encoder) ·
Ollama · pandas · pandera · pytest · GitHub Actions · Docker
 
## Data
 
[UCSD Book Graph (Goodreads)](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html),
for academic use only. Raw files are not included in this repo.
 
- Mengting Wan, Julian McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL 2019.
 
Inspired by [t-redactyl/llm-semantic-book-recommender](https://github.com/t-redactyl/llm-semantic-book-recommender).
 
 