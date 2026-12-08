"""Retrieval and search functionality for the RAG system."""

from pathlib import Path
from typing import Any, List, Literal

import json
import pickle
import numpy as np
from pydantic import ValidationError
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.models import (
    Chunk,
    MinimalSource,
    RagMode,
    StudentSearchResults,
    RagDataset,
    MinimalSearchResults,
    CodeChunk,
    MarkdownChunk,
)
from src.indexing.indexing import Indexer
from src.embeddings.embedder import Embedder
from src.vectorstore.db import VectorDatabase


class Retriever:
    """Retriever class for searching the index."""

    def __init__(
        self,
        bm25_index_file: Path | str,
        vector_index_file: Path | str | None = None,
        mode: RagMode = RagMode.LEXICAL,
    ) -> None:
        """Initialize the retriever and load its persisted lexical index.

        Args:
            bm25_index_file: Path to the persisted BM25 index.
            vector_index_file: Path to the vector database.
            mode: Retrieval mode controlling which indexes are required.

        Raises:
            FileNotFoundError: If lexical or hybrid mode is selected and the
                BM25 index does not exist.
            ValueError: If the persisted BM25 index is invalid or cannot be
                loaded.
        """
        self.bm25_index_file = Path(bm25_index_file)
        self.vector_index_file = (
            Path(vector_index_file) if vector_index_file is not None else None
        )
        self.mode = mode
        self.bm25_by_type: dict[str, BM25Okapi] = {}
        self.chunks_by_type: dict[str, list[Chunk]] = {}
        self.bm25_all: BM25Okapi | None = None
        self.chunks_all: list[Chunk] = []
        self.chunks = []
        self._chunks_by_source = {}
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

    def _vector_record_to_chunk(self, record: dict[str, Any]) -> Chunk:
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

    def _load_index(
        self,
    ) -> tuple[
        dict[str, BM25Okapi],
        dict[str, list[Chunk]],
        BM25Okapi,
        list[Chunk],
    ]:
        """Load and validate all BM25 indexes once per retriever."""
        try:
            with self.bm25_index_file.open("rb") as bm25_index_file:
                persisted_index = pickle.load(bm25_index_file)
            if not isinstance(persisted_index, dict):
                raise TypeError("Persisted index must be a dictionary.")

            bm25_by_type = persisted_index["bm25_by_type"]
            chunks_by_type = persisted_index["chunks_by_type"]
            if (
                not isinstance(bm25_by_type, dict)
                or not isinstance(chunks_by_type, dict)
                or set(bm25_by_type) != set(chunks_by_type)
                or not set(bm25_by_type).issubset({"code", "markdown"})
            ):
                raise TypeError(
                    "Persisted typed index has invalid collections."
                )

            bm25_all = persisted_index.get("bm25_all")
            chunks_all = persisted_index.get("chunks_all")
            if not isinstance(bm25_all, BM25Okapi):
                raise TypeError(
                    "Persisted index is missing the unified BM25 index. "
                    "Rebuild it with `make index`."
                )
            if not isinstance(chunks_all, list):
                raise TypeError(
                    "Persisted index is missing the unified chunk list. "
                    "Rebuild it with `make index`."
                )
            if bm25_all.corpus_size != len(chunks_all):
                raise TypeError(
                    "Unified BM25 corpus and chunk list have mismatched "
                    "sizes. Rebuild it with `make index`."
                )
            return (
                bm25_by_type,
                chunks_by_type,
                bm25_all,
                chunks_all,
            )
        except (
            EOFError,
            KeyError,
            OSError,
            pickle.PickleError,
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                f"Error loading index file '{self.bm25_index_file}': {error}"
            ) from error

    @staticmethod
    def _rank_top_k(
        bm25_index: BM25Okapi,
        tokenized_query: list[str],
        k: int,
    ) -> list[int]:
        """Return the indices of the top-k BM25 results, best first."""
        scores = bm25_index.get_scores(tokenized_query)
        top_indices = np.argpartition(scores, -k)[-k:]
        return [
            int(index)
            for index in sorted(
                top_indices,
                key=lambda index: float(scores[int(index)]),
                reverse=True,
            )
        ]

    @staticmethod
    def _tokenize_query(
        query: str,
        split_camel_case: bool,
    ) -> list[str]:
        """Tokenize a query and reject queries with no searchable terms."""
        tokenized_query = Indexer.tokenize(
            query,
            split_camel_case=split_camel_case,
        )
        if not tokenized_query:
            raise ValueError(
                "Query string must contain at least one valid token "
                "after tokenization."
            )
        return tokenized_query

    def _validate_query_request(self, query: str, k: int) -> None:
        """Validate index availability and basic query arguments."""
        if (
            not query
            or not isinstance(query, str)
            or query.strip() == ""
            or len(query) > 1000
            or len(query) < 5
        ):
            raise ValueError(
                "query cannot be empty and must be between 5 and "
                "1000 characters."
            )
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")

    def _validate_query_options(
        self,
        k: int,
        data_type: type[MinimalSource] | type[Chunk],
        chunk_type: Literal["code", "markdown"] | None,
    ) -> Literal["code", "markdown"] | None:
        """Validate result options and return the selected chunk type."""
        if data_type not in (Chunk, MinimalSource):
            raise ValueError("data_type must be Chunk or MinimalSource.")
        if chunk_type not in (None, "code", "markdown"):
            raise ValueError("chunk_type must be 'code' or 'markdown'.")

        if self.mode == RagMode.SEMANTIC:
            if chunk_type is not None:
                raise ValueError(
                    "Filtering by chunk_type is not supported in semantic mode"
                )
            selected_count = self.vector_db.count_records("chunks")
        elif chunk_type is None:
            selected_count = len(self.chunks_all)
        else:
            if chunk_type not in self.bm25_by_type:
                raise ValueError(
                    f"No {chunk_type} chunks are available in the index."
                )
            selected_count = len(self.chunks_by_type[chunk_type])

        if k > selected_count:
            raise ValueError("k cannot be greater than the number of chunks.")
        return chunk_type

    def _chunks_to_minimal_sources(
        self,
        chunks: list[Chunk]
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

    def _lexical_search(
        self,
        query: str,
        k: int,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> list[Chunk]:
        """Retrieve chunks using BM25."""
        if chunk_type is None:
            if self.bm25_all is None:
                raise ValueError("BM25 index is unavailable.")
            tokenized_query = self._tokenize_query(
                query,
                split_camel_case=True,
            )
            chunks = self.chunks_all
            indices = self._rank_top_k(self.bm25_all, tokenized_query, k)
        elif chunk_type in ("code", "markdown"):
            tokenized_query = self._tokenize_query(
                query,
                split_camel_case=chunk_type == "code",
            )
            chunks = self.chunks_by_type[chunk_type]
            indices = self._rank_top_k(
                self.bm25_by_type[chunk_type],
                tokenized_query,
                k,
            )
        return [Chunk.model_validate(chunks[index]) for index in indices]

    def _semantic_search(
        self,
        query: str,
        k: int
    ) -> List[Chunk]:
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
            top_k=k
        )
        return [
            self._vector_record_to_chunk(record)
            for record in records
        ]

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
            k
        )
        return combined_results

    def query(
        self,
        query: str,
        k: int = 5,
        data_type: type[MinimalSource] | type[Chunk] = MinimalSource,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> list[Any]:
        """Retrieve the top-k results for the given query."""
        self._validate_query_request(query, k)
        self._validate_query_options(
            k,
            data_type,
            chunk_type,
        )

        if self.mode == RagMode.LEXICAL:
            results = self._lexical_search(query, k, chunk_type)
        elif self.mode == RagMode.SEMANTIC:
            results = self._semantic_search(query, k)
        elif self.mode == RagMode.HYBRID:
            lexical = self._lexical_search(query, k, chunk_type)
            semantic = self._semantic_search(query, k)
            results = self._hybrid_search(lexical, semantic, k, chunk_type)
        if data_type is MinimalSource:
            return self._chunks_to_minimal_sources(results)
        return results

    def query_batch(
        self,
        dataset_path: Path,
        save_directory: Path,
        k: int = 5,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> Path:
        """Retrieve the top-k results for each question in a dataset."""
        if not dataset_path.exists():
            raise FileNotFoundError("Dataset file not found.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        try:
            save_directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ValueError(
                f"Error creating saved directory: {error}"
            ) from error

        # Load the dataset
        try:
            with dataset_path.open('r', encoding='utf-8') as file:
                rag_dataset = RagDataset.model_validate(json.load(file))
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValidationError,
        ) as error:
            raise ValueError(
                f"Error loading or validating dataset file: {error}"
            ) from error

        results: List[MinimalSearchResults] = []
        for question in tqdm(
            rag_dataset.rag_questions,
            desc="Retrieving dataset questions",
            unit=" question",
        ):
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self.query(
                    question.question,
                    k,
                    MinimalSource,
                    chunk_type,
                )
            ))
        try:
            search_result = StudentSearchResults(search_results=results, k=k)
            result_path = save_directory / dataset_path.name
            with result_path.open('w', encoding='utf-8') as f:
                json.dump(search_result.model_dump(), f, indent=4)
        except (OSError, TypeError, ValueError) as e:
            raise ValueError(f"Error saving search results: {e}") from e
        return result_path
