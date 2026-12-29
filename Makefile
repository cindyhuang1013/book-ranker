.PHONY: install download data eval-queries index eval-set tune eval baseline gate serve test test-all lint sweep

install:           
	pip install -e ".[ml,dev]"

download:           ## Download the raw Goodreads files to data/raw. 
	python -m book_ranker.data.ingest

data:               ## Load and clean book data, add author, genre, and emotion features, and write Parquet
	python -m book_ranker.features.build

index:              ## Build the Chroma vector index and the BM25 index
	python -m book_ranker.retrieval.dense
	python -m book_ranker.retrieval.bm25

eval-set:           ## Use an LLM to generate evaluation queries and grade candidate books 
	python -m book_ranker.eval.build_eval_set

sweep:              ## Compare cross-encoder settings (accuracy vs latency) on dev
	python -m book_ranker.eval.sweep_rerank

tune:               ## Tune scoring weights on the development set. Remember to change params in config
	python -m book_ranker.eval.tune

eval:               ## Compare all methods on the test set and save the results to eval/results.json
	python -m book_ranker.eval.run_eval

baseline:           ## Save the current results as the baseline
	cp eval/results.json eval/baseline.json

gate:               ## Run the same evaluation quality check used in CI
	python scripts/check_eval_gate.py --strict

serve:              ## Start the API. Open http://localhost:8000/docs for interactive documentation.
	uvicorn book_ranker.api.main:app --reload

test:               ## Run unit tests and skip integration tests
	pytest -q -m "not integration"

test-all:           ## Run all tests
	pytest -q

lint:               ## Check source code, tests, and scripts with Ruff
	ruff check src tests scripts