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
  Hybrid recall lifts Recall@100 from 0.66 to 0.95, and reranking lifts NDCG@10 from 0.48
  (BM25) to 0.63.
- **RAG explanations:** a local LLM explains the top results using only their descriptions.
- **LLM-built eval set:** 149 generated queries, pooled candidates graded 0–3 by an LLM judge,
  split into dev (74) and test (75).
- **Tuned on dev, reported on test:** a sweep over reranking depth showed that reranking
  50 candidates beats 150 and cuts end-to-end CPU p95 latency from 2.4 s to 1.1 s.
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
         └─ BM25 search ──────→ top 100 ─┴─ merge (RRF) → top 50 candidates
                                                   │
                     cross-encoder (ms-marco-MiniLM) + small popularity boost
                                                   │
                                     top 10 → (optional) LLM explanation
 
CI/CD
  every push / PR:  lint → unit tests → eval gate (NDCG must not drop)
  main branch:      build Docker image → push to GHCR
```
 
1. **Find candidates.** Two searches run in parallel. Keyword search is good at names
   ("Tolkien"); vector search is good at meaning ("a heartbreaking war story").
   Their results are merged.
2. **Rank.** A cross-encoder reads the query and each of the top 50 candidates together
   and scores how well they match. A small popularity boost breaks near-ties.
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
make eval-set                      # build the eval set (slow: a few hours on a laptop)
BOOK_RANKER_DEVICE=cpu make sweep  # pick reranking depth on dev (accuracy vs CPU latency)
make tune                          # pick scoring weights on dev
make eval                          # compare methods on test
make baseline                      # save the results as the CI baseline
 
BOOK_RANKER_DEVICE=cpu make serve  # then, in another terminal:
python scripts/measure_latency.py  # end-to-end API latency on the test queries
```
 
### Results on the test split (75 queries)
 
| Method | NDCG@10 | MRR | Recall@100 | Seed MRR |
|---|---|---|---|---|
| Keyword (BM25) | 0.478 | 0.798 | 0.656 | 0.332 |
| Vectors (bi-encoder, bge-small) | 0.504 | 0.838 | 0.641 | 0.279 |
| Hybrid (RRF) | 0.571 | 0.904 | **0.952** | 0.368 |
| Hybrid + CE | **0.630** | 0.906 | 0.881 | 0.456 |
| **Hybrid + CE + popularity (final)** | 0.629 | **0.920** | 0.881 | **0.462** |
 
CE = cross-encoder. Final config: rerank the top 50 RRF candidates, 1,000 characters
per book, `w_pop = 0.05`, `w_tone = 0`.
 
- **NDCG@10**: how good the top 10 is overall.
- **MRR**: how high the first relevant book ranks.
- **Recall@100**: how many of the relevant books are found in the top 100.
- **Seed MRR**: how high the book the query was written from ranks.
 
### Choosing the reranking depth
 
How many RRF candidates should the cross-encoder rerank? Swept on **dev**, timed on CPU:
 
| Candidates reranked | NDCG@10 (dev) | Reranking p95 (CPU) |
|---|---|---|
| 25 | 0.554 | 365 ms |
| **50** | **0.558** | **682 ms** |
| 100 | 0.544 | 1,330 ms |
| 150 | 0.545 | 1,998 ms |
 
All rows use 1,000 characters per book. Shorter descriptions hurt, especially at 300 characters.
 
End-to-end `POST /search` latency on CPU (HTTP + retrieval + reranking, no LLM explanation),
75 test queries, measured with `scripts/measure_latency.py`:
 
| Candidates reranked | p50 | p95 |
|---|---|---|
| 150 | 2,211 ms | 2,446 ms |
| **50 (final)** | **954 ms** | **1,127 ms** |
 
### What the numbers show
 
- **Hybrid retrieval is the biggest win.** Keyword and vector search each find about 65%
  of the relevant books in their top 100. Merged, they find 95%.
- **Reranking 50 candidates beats 150.** On test, NDCG@10 rose from 0.597 to 0.630 with
  Seed MRR unchanged, and end-to-end CPU p95 latency dropped from 2.4 s to 1.1 s.
  Lower-ranked RRF candidates are mostly noise that the cross-encoder sometimes
  promotes by mistake.
- **Popularity is roughly neutral.** The weight chosen on dev (`w_pop = 0.05`) leaves
  NDCG@10 flat on test (−0.001) and slightly improves MRR (+0.014). Tone boosts did not
  help and are off.
 
Labels come from a small local LLM, so they're noisy. Treat the numbers as a
comparison between methods, not an absolute score.
 
## Quality checks in CI
 
Every push runs lint, unit tests, and an **eval gate**: the committed results must match
the current config, and NDCG@10 must not drop more than 0.01 below the saved baseline.
This catches changes that quietly make search worse.
 
## Engineering note
 
**NaN scores on CPU.** Recent transformers versions memory-map model weights. On macOS
CPU, some of these tensors are misaligned and matrix multiplication returns NaN, so
reranking silently fell back to RRF order. Weights are now copied into regular memory
after loading, and the scorer raises an error if it ever sees NaN.
`BOOK_RANKER_DEVICE=cpu` forces CPU, which is how the CPU numbers above were measured.
 
## Tech
 
FastAPI · ChromaDB · rank-bm25 · sentence-transformers (bge-small, ms-marco cross-encoder) ·
Ollama · pandas · pandera · pytest · GitHub Actions · Docker
 
## Data
 
[UCSD Book Graph (Goodreads)](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html),
for academic use only. Raw files are not included in this repo.
 
- Mengting Wan, Julian McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL 2019.
 
Inspired by [t-redactyl/llm-semantic-book-recommender](https://github.com/t-redactyl/llm-semantic-book-recommender).
 