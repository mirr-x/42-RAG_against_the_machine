"""Embedding Module for generating sentence embeddings."""

from typing import cast

from sentence_transformers import SentenceTransformer


class Embedder:
    """Generate sentence embeddings using a sentence-transformer model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the embedder with a sentence-transformer model."""
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cuda")

    def embed(self, text: str) -> list[float]:
        """Generate an embedding for a single text.

        Args:
            text (str): The text to embed.

        Returns:
            List[float]: The generated embedding.
        """
        try:
            embedding = self.model.encode(text, normalize_embeddings=True)
            return cast(list[float], embedding.tolist())
        except (TypeError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Failed to generate embedding: {exc}") from exc

    def embed_many(
        self,
        texts: list[str],
        show_progress_bar: bool = False
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts (List[str]): The texts to embed.
            show_progress_bar (bool, optional): Whether to display an encoding
                progress bar. Defaults to False.

        Returns:
            List[List[float]]: The generated embeddings.
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=show_progress_bar,
            )
            return cast(list[list[float]], embeddings.tolist())
        except (TypeError, ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"Failed to generate embeddings: {exc}"
            ) from exc
