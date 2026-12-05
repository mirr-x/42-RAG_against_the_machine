"""Embedding Module for generating sentence embeddings."""

from typing import List

from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> List[float]:
        try:
            embedding = self.model.encode(text)
            return embedding.tolist()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Failed to generate embedding: {exc}") from exc