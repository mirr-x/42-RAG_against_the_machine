"""Build and persist semantic vector indexes."""

from pathlib import Path

from src.embeddings.embedder import Embedder
from src.models import Chunk
from src.vectorstore.db import VectorDatabase

from .index_lexical import build_search_document


def validate_vector_index(vector_index_file: Path) -> bool:
    """Return whether the persisted vector table can be opened."""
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

    vector_db = VectorDatabase(db_path=str(vector_index_file))
    embedder = Embedder()
    texts = [build_search_document(chunk) for chunk in chunks]
    embeddings = embedder.embed_many(texts, show_progress_bar=True)

    records = [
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
    vector_db.create_table(
        table_name="chunks",
        records=records,
        mode="overwrite",
    )
