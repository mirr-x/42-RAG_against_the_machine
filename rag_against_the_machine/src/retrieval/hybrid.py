"""Hybrid reciprocal-rank-fusion retrieval methods."""

from typing import Literal

from src.models import Chunk


class HybridMixin:
    """Provide hybrid ranking behavior."""

    @staticmethod
    def _reciprocal_rank_fusion(
        rankings: list[list[Chunk]],
        k: int,
    ) -> list[Chunk]:
        """Combine ranked chunk lists using Reciprocal Rank Fusion."""
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for ranking in rankings:
            for rank, chunk in enumerate(ranking, start=1):
                scores[chunk.id] = scores.get(chunk.id, 0.0) + (
                    1 / (60 + rank)
                )
                chunks[chunk.id] = chunk
        ranked_chunks = sorted(
            chunks.values(),
            key=lambda chunk: scores[chunk.id],
            reverse=True,
        )
        return ranked_chunks[:k]

    def _hybrid_search(
        self,
        lexical_results: list[Chunk],
        semantic_results: list[Chunk],
        k: int,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> list[Chunk]:
        """Combine lexical and semantic search results."""
        if chunk_type in ("code", "markdown"):
            semantic_results = [
                chunk for chunk in semantic_results
                if chunk.chunk_type == chunk_type
            ]
        combined_results = self._reciprocal_rank_fusion(
            [lexical_results, semantic_results],
            k,
        )
        return combined_results
