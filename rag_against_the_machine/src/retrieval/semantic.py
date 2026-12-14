"""Semantic vector record conversion and retrieval methods."""

from typing import Any, List

from src.models import Chunk, CodeChunk, MarkdownChunk
from src.vectorstore.db import Record, VectorDatabase


class SemanticMixin:
    """Provide semantic vector retrieval behavior."""

    embedder: Any
    vector_db: VectorDatabase

    def _vector_record_to_chunk(self, record: Record) -> Chunk:
        """Convert a vector database record into a validated chunk.

        Args:
            record: Serialized vector record containing chunk data and
                metadata.

        Returns:
            A validated ``Chunk`` with code or Markdown metadata.

        Raises:
            ValueError: If the record contains an unsupported chunk type.
            ValidationError: If the record or its metadata is invalid.
        """
        metadata: CodeChunk | MarkdownChunk
        if record["chunk_type"] == "code":
            metadata = CodeChunk.model_validate(record["metadata"])
        elif record["chunk_type"] == "markdown":
            metadata = MarkdownChunk.model_validate(record["metadata"])
        else:
            raise ValueError(
                f"Unknown chunk type: {record['chunk_type']}"
            )

        return Chunk(
            id=record["id"],
            content=record["content"],
            file_path=record["file_path"],
            chunk_type=record["chunk_type"],
            first_character_index=record["first_character_index"],
            last_character_index=record["last_character_index"],
            metadata=metadata,
        )

    def _semantic_search(self, query: str, k: int) -> List[Chunk]:
        """Summary.

        Args:
            query (str): Description.
            k (int): Description.

        Returns:
            List[Chunk]: Description.
        """
        query_vector = self.embedder.embed(query)

        records = self.vector_db.search(
            table_name="chunks",
            query_vector=query_vector,
            top_k=k,
        )
        return [
            self._vector_record_to_chunk(record)
            for record in records
        ]
