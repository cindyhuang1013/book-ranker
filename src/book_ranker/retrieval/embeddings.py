from langchain_core.embeddings import Embeddings


class LocalEmbeddings(Embeddings):
    """
    Generate embeddings locally with sentence-transformers, with no API costs.
    """

    def __init__(self, model_name: str, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer

        from book_ranker.config import get_device
        from book_ranker.torch_utils import copy_weights_to_ram

        self.model = SentenceTransformer(model_name, device=get_device())
        copy_weights_to_ram(self.model)
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True
        )
        return embeddings.tolist()

    def embed_query(self, text) -> list[float]:
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True).tolist()


def get_embeddings(retrieval_cfg: dict):
    return LocalEmbeddings(retrieval_cfg["embedding_model"], retrieval_cfg["query_prefix"])
