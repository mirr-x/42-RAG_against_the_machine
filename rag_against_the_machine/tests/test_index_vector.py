"""Tests for semantic vector index generation and embedding reuse."""

from hashlib import sha256
from pathlib import Path

from src.indexing.index_lexical import build_search_document
from src.indexing.index_vector import build_vector_index
from src.models import Chunk, CodeChunk
from src.vectorstore.db import VectorDatabase


class StubEmbedder:
    model_name = "test-model"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_many(
        self,
        texts: list[str],
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        self.calls.append(texts)
        return [[1.0, 2.0] for _ in texts]


def _chunk() -> Chunk:
    content = "return value"
    return Chunk(
        id="chunk-1",
        content=content,
        file_path="src/example.py",
        chunk_type="code",
        first_character_index=0,
        last_character_index=len(content) - 1,
        metadata=CodeChunk(
            name="example",
            type="function",
            signature="def example()",
        ),
    )


def test_build_vector_index_handles_missing_table_and_reuses_embeddings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    embedder = StubEmbedder()
    monkeypatch.setattr(
        "src.indexing.index_vector.Embedder",
        lambda: embedder,
    )
    chunks = [_chunk()]
    index_path = tmp_path / "vector_db"

    build_vector_index(chunks, index_path)
    build_vector_index(chunks, index_path)

    search_document = build_search_document(chunks[0])
    chunk_hash = sha256(
        f"{embedder.model_name}::{search_document}".encode("utf-8")
    ).hexdigest()
    records = VectorDatabase(str(index_path)).get_records_by_hashes(
        "chunks",
        [chunk_hash],
    )

    assert embedder.calls == [[search_document]]
    assert len(records) == 1
    assert records[0]["chunk_hash"] == chunk_hash
    assert records[0]["vector"] == [1.0, 2.0]
