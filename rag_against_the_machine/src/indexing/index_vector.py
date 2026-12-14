"""Build and persist semantic vector indexes."""

from hashlib import sha256
from pathlib import Path

from src.models import Chunk
from src.vectorstore.db import Record, VectorDatabase

from src.embeddings.embedder import Embedder

from .index_lexical import build_search_document


def _build_records(
    chunks: list[Chunk],
    embedder: Embedder,
    vector_db: VectorDatabase,
) -> list[Record]:
    """Convert chunks and embeddings into vector records."""
    hash_text_map = {}
    chunk_hashes = []

    for chunk in chunks:
        text = build_search_document(chunk)
        hash_ = sha256(
            f'{embedder.model_name}::{text}'.encode('utf-8')
        ).hexdigest()

        hash_text_map[hash_] = text
        chunk_hashes.append(hash_)

    existing_records = vector_db.get_records_by_hashes(
        table_name="chunks",
        chunk_hashes=hash_text_map.keys(),
    )
    existing_records_by_hash = {
        record["chunk_hash"]: record for record in existing_records
    }

    missing_hashes = [
        h for h in hash_text_map if h not in existing_records_by_hash
    ]

    new_embeddings = embedder.embed_many(
        [hash_text_map[h] for h in missing_hashes],
        show_progress_bar=True,
    ) if missing_hashes else []

    hash_embeddings = {}

    for h, record in existing_records_by_hash.items():
        hash_embeddings[h] = record["vector"]

    for h, embedding in zip(missing_hashes, new_embeddings):
        hash_embeddings[h] = embedding

    return [
        {
            "id": chunk.id,
            "chunk_hash": h,
            "vector": hash_embeddings[h],
            "content": chunk.content,
            "file_path": chunk.file_path,
            "chunk_type": chunk.chunk_type,
            "first_character_index": chunk.first_character_index,
            "last_character_index": chunk.last_character_index,
            "metadata": chunk.metadata.model_dump(),
        }
        for chunk, h in zip(chunks, chunk_hashes)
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

    vector_db = VectorDatabase(db_path=str(vector_index_file))
    embedder = Embedder()
    records = _build_records(chunks, embedder, vector_db)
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

    vector_db = VectorDatabase(db_path=str(vector_index_file))
    records: list[Record] = []
    if chunks:
        embedder = Embedder()
        records = _build_records(chunks, embedder, vector_db)

    vector_db.delete_records("chunks", affected_file_paths)
    if records:
        vector_db.add_records(
            table_name="chunks",
            records=records,
        )
