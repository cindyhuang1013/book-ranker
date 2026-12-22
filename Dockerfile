FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir "torch<2.15" --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml .
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[ml]"


RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"


EXPOSE 8000
CMD ["uvicorn", "book_ranker.api.main:app", "--host", "0.0.0.0", "--port", "8000"]