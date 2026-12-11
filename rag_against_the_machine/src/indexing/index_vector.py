"""Build and persist semantic vector indexes."""

from pathlib import Path

from src.models import Chunk
from src.vectorstore.db import VectorDatabase

from .index_lexical import build_search_document


def _build_records(
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> list[dict[str, object]]:
    """Convert chunks and embeddings into vector records."""
    return [
        {
            "id": chunk.id,
            "vector": embedding,
            "content": chunk.content,
            "file_path": chunk.file_path,
            "chunk_type": chunk.chunk_type,
            "first_character_index": chunk.first_character_index,
            "last_character_index": chunk.last_character_index,
            "metadata": chunk.metadata.model_dump(),
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]


def validate_vector_index(vector_index_file: Path | None) -> bool:
    """Return whether the persisted vector table can be opened."""
    if vector_index_file is None:
        return False
    try:
        vector_db = VectorDatabase(db_path=str(vector_index_file))
        vector_db.count_records("chunks")
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def build_vector_index(
    chunks: list[Chunk],
    vector_index_file: Path | None,
) -> None:
    """Embed chunks and overwrite the persisted vector index."""
    if vector_index_file is None:
        raise ValueError("Vector index file is not configured.")

    from src.embeddings.embedder import Embedder

    vector_db = VectorDatabase(db_path=str(vector_index_file))
    embedder = Embedder()
    texts = [build_search_document(chunk) for chunk in chunks]
    embeddings = embedder.embed_many(texts, show_progress_bar=True)

    records = _build_records(chunks, embeddings)
    vector_db.create_table(
        table_name="chunks",
        records=records,
        mode="overwrite",
    )


def update_vector_index(
    chunks: list[Chunk],
    vector_index_file: Path | None,
    affected_file_paths: set[str],
) -> None:
    """Replace vector records only for affected source files."""
    if vector_index_file is None:
        raise ValueError("Vector index file is not configured.")

    from src.embeddings.embedder import Embedder

    vector_db = VectorDatabase(db_path=str(vector_index_file))
    records: list[dict[str, object]] = []
    if chunks:
        embedder = Embedder()
        texts = [build_search_document(chunk) for chunk in chunks]
        embeddings = embedder.embed_many(texts, show_progress_bar=True)
        records = _build_records(chunks, embeddings)

    vector_db.delete_records("chunks", affected_file_paths)
    if records:
        vector_db.add_records(
            table_name="chunks",
            records=records,
        )
