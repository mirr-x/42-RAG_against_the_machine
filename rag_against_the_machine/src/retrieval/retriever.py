"""Retriever orchestration for the RAG retrieval pipeline."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from src.cache.cache import SqlCache
from src.config import CACHE_DB_FILE
from src.embeddings.embedder import Embedder
from src.indexing import Indexer
from src.models import Chunk, MinimalSource, RagMode
from src.vectorstore.db import VectorDatabase

from .dataset import DatasetMixin
from .hybrid import HybridMixin
from .lexical import LexicalMixin
from .semantic import SemanticMixin
from .validation import ValidationMixin


class Retriever(
    LexicalMixin,
    SemanticMixin,
    HybridMixin,
    ValidationMixin,
    DatasetMixin,
):
    """Retriever class for searching the index."""

    def __init__(
        self,
        bm25_index_file: Path | str,
        vector_index_file: Path | str | None = None,
        mode: RagMode = RagMode.LEXICAL,
        cache_file: Path | str = CACHE_DB_FILE,
    ) -> None:
        """Initialize the retriever and load its persisted lexical index."""
        self.bm25_index_file = Path(bm25_index_file)
        self.vector_index_file = (
            Path(vector_index_file) if vector_index_file is not None else None
        )
        self.cache_file = Path(cache_file)
        self.mode = mode
        index_paths = (
            self.bm25_index_file
            if mode in (RagMode.LEXICAL, RagMode.HYBRID)
            else None,
            self.vector_index_file
            if mode in (RagMode.SEMANTIC, RagMode.HYBRID)
            else None,
        )
        self.cache_fingerprint: bytes = Indexer.index_fingerprint(index_paths)
        self.cache = SqlCache(db_path=self.cache_file)
        self.bm25_by_type: dict[str, BM25Okapi] = {}
        self.chunks_by_type: dict[str, list[Chunk]] = {}
        self.bm25_all: BM25Okapi | None = None
        self.chunks_all: list[Chunk] = []
        self.chunks: list[Chunk] = []
        self._chunks_by_source: dict[tuple[str, int, int], Chunk] = {}
        if mode in (RagMode.LEXICAL, RagMode.HYBRID):
            if not self.bm25_index_file.exists():
                raise FileNotFoundError(
                    f"Index file not found: '{self.bm25_index_file}'. "
                    "Build it first with `make index`."
                )
            (
                self.bm25_by_type,
                self.chunks_by_type,
                self.bm25_all,
                self.chunks_all,
            ) = self._load_index()
            self.chunks = self.chunks_all

            for chunk in self.chunks:
                source_key = (
                    chunk.file_path,
                    chunk.first_character_index,
                    chunk.last_character_index,
                )
                self._chunks_by_source[source_key] = chunk

        if mode in (RagMode.SEMANTIC, RagMode.HYBRID):
            if self.vector_index_file is None:
                raise FileNotFoundError("Vector index not configured.")
            if not self.vector_index_file.exists():
                raise FileNotFoundError(
                    f"Vector index not found: '{self.vector_index_file}'."
                )
            self.embedder = Embedder()
            self.vector_db = VectorDatabase(
                db_path=str(self.vector_index_file)
            )

    def _query_cache_key(
        self,
        query: str,
        k: int,
        chunk_type: str | None,
    ) -> str:
        settings = [
            self.mode.value,
            self.cache_fingerprint.decode("utf-8"),
            query,
            k,
            chunk_type,
        ]

        encoded = json.dumps(settings, separators=(",", ":"))
        return sha256(encoded.encode("utf-8")).hexdigest()

    def resolve_sources(self, sources: list[MinimalSource]) -> list[Chunk]:
        """Resolve search-result file offsets to their indexed chunks."""
        resolved: list[Chunk] = []
        for source in sources:
            source_key = (
                source.file_path,
                source.first_character_index,
                source.last_character_index,
            )
            chunk = self._chunks_by_source.get(source_key)
            if chunk is None:
                raise ValueError(
                    "Search result source does not match any indexed chunk: "
                    f"'{source.file_path}' "
                    f"[{source.first_character_index}:"
                    f"{source.last_character_index}]."
                )
            resolved.append(chunk)
        return resolved

    def _chunks_to_minimal_sources(
        self,
        chunks: list[Chunk],
    ) -> list[MinimalSource]:
        """Convert a list of Chunk objects to MinimalSource objects."""
        sources: list[MinimalSource] = []
        for chunk in chunks:
            source_key = (
                chunk.file_path,
                chunk.first_character_index,
                chunk.last_character_index,
            )
            self._chunks_by_source[source_key] = chunk
            sources.append(MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            ))
        return sources

    def query(
        self,
        query: str,
        k: int = 5,
        data_type: type[MinimalSource] | type[Chunk] = MinimalSource,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> list[Any]:
        """Retrieve the top-k results for the given query."""
        self._validate_query_request(query, k)
        self._validate_query_options(k, data_type, chunk_type)

        query_key = self._query_cache_key(query, k, chunk_type)
        results = self.cache.get(query_key)
        if results is None:
            if self.mode == RagMode.LEXICAL:
                results = self._lexical_search(query, k, chunk_type)
            elif self.mode == RagMode.SEMANTIC:
                results = self._semantic_search(query, k)
            elif self.mode == RagMode.HYBRID:
                lexical = self._lexical_search(query, k, chunk_type)
                semantic = self._semantic_search(query, k)
                results = self._hybrid_search(
                    lexical,
                    semantic,
                    k,
                    chunk_type,
                )
            else:
                raise ValueError(f"Unsupported retrieval mode: {self.mode}")
            self.cache.insert(query_key, results)

        if data_type is MinimalSource:
            return self._chunks_to_minimal_sources(results)
        return results

    def close(self) -> None:
        """Close retriever-owned resources."""
        self.cache.close()

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
        
