"""
Stage 2: Rescore candidate books with a cross-encoder.

The bi-encoder (BGE-small) encodes the query and each book separately,
then compares their embeddings. This makes retrieval fast, though it
can miss details about how the query relates to the book.

The cross-encoder reads the query and the book's text together and
outputs a relevance score directly. This can improve ranking quality
but takes more computation, so it runs only on the roughly 150
candidates retrieved in Stage 1.
"""
import numpy as np


def format_book_text(doc) -> str:
    return f"{doc.metadata.get('title_and_subtitle', '')}. {doc.page_content}"


class CrossEncoderScorer:
    def __init__(self, model_name: str, max_chars: int = 1000, batch_size: int = 32, model=None):
        if model is None:
            from sentence_transformers import CrossEncoder

            from book_ranker.config import get_device
            from book_ranker.torch_utils import copy_weights_to_ram

            model = CrossEncoder(model_name, device=get_device())
            copy_weights_to_ram(model)

        self.model = model
        self.max_chars = max_chars
        self.batch_size = batch_size

    def score(self, query: str, docs) -> np.ndarray:
        if not docs:
            return np.array([])
        pairs = []
        for doc in docs:
            book_text = format_book_text(doc)
            book_text = book_text[: self.max_chars]
            pairs.append((query, book_text))

        scores = np.asarray(self.model.predict(pairs, batch_size=self.batch_size), dtype=float)
        if np.isnan(scores).any():
            raise RuntimeError("Cross-encoder returned NaN scores. Check the model and device.")
        return scores
