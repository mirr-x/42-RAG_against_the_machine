"""Embedding Module for generating sentence embeddings."""

from typing import List

from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> List[float]:
        return self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=True
        ).tolist()

# if __name__ == "__main__":
#     embedder = Embedder()
#     text = "hello"
#     embedding = embedder.embed(text)
#     print(len(embedding))
#     # print(f"Embedding for '{text}': {embedding}")