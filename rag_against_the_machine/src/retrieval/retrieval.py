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
        bm25_index_file: Path,
        vector_index_file: Path,
        mode: RagMode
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
        self.bm25_index_file = bm25_index_file
        self.vector_index_file = vector_index_file
        self.mode = mode
        self.bm25_by_type = {}
        self.chunks_by_type = {}
        self.bm25_all = None
        self.chunks_all = []
        self.chunks = []
        self._chunks_by_source = {}
        if mode in (RagMode.LEXICAL, RagMode.HYBRID):
            if not self.bm25_index_file.exists():
                raise FileNotFoundError(
                    f"BM25 index not found: '{self.bm25_index_file}'."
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

    def query(
        self,
        query: str,
        k: int = 5,
        data_type: type[MinimalSource] | type[Chunk] = MinimalSource,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> list[Any]:
        """Retrieve the top-k results for the given query."""
        if not self.bm25_index_file.exists():
            raise FileNotFoundError(
                f"Index file not found: '{self.bm25_index_file}'. "
                "Build it first with `python -m src index`."
            )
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

        if data_type not in (Chunk, MinimalSource):
            raise ValueError("data_type must be Chunk or MinimalSource.")
        if chunk_type not in (None, "code", "markdown"):
            raise ValueError("chunk_type must be 'code' or 'markdown'.")
        selected_types: list[str]
        if chunk_type is not None:
            if chunk_type not in self.bm25_by_type:
                raise ValueError(
                    f"No {chunk_type} chunks are available in the index."
                )
            selected_types = [chunk_type]
            selected_count = len(self.chunks_by_type[chunk_type])
        else:
            selected_types = []
            selected_count = len(self.chunks_all)
        if k > selected_count:
            raise ValueError("k cannot be greater than the number of chunks.")

        if chunk_type is None:
            tokenized_query = Indexer.tokenize(
                query,
                split_camel_case=True,
            )
            if not tokenized_query:
                raise ValueError(
                    "Query string must contain at least one valid token "
                    "after tokenization."
                )
            scores = self.bm25_all.get_scores(tokenized_query)
            top_indices = np.argpartition(scores, -k)[-k:]
            top_indices_sorted = sorted(
                top_indices,
                key=lambda i: float(scores[i]),
                reverse=True,
            )
            top_k_sorted = [
                ("all", int(index)) for index in top_indices_sorted
            ]
        else:
            index_type = selected_types[0]
            tokenized_query = Indexer.tokenize(
                query,
                split_camel_case=index_type == "code",
            )
            if not tokenized_query:
                raise ValueError(
                    "Query string must contain at least one valid token "
                    "after tokenization."
                )
            scores = self.bm25_by_type[index_type].get_scores(
                tokenized_query
            )
            top_indices = np.argpartition(scores, -k)[-k:]
            top_indices_sorted = sorted(
                top_indices,
                key=lambda i: float(scores[int(i)]),
                reverse=True,
            )
            top_k_sorted = [
                (index_type, int(index))
                for index in top_indices_sorted
            ]

        top_k_results: list[MinimalSource | Chunk] = []
        for index_type, index in top_k_sorted:
            if index_type == "all":
                chunk = self.chunks_all[index]
            else:
                chunk = self.chunks_by_type[index_type][index]

            if data_type == Chunk:
                top_k_results.append(Chunk.model_validate(chunk))
            elif data_type == MinimalSource:
                top_k_results.append(MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index
                ))
        return top_k_results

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
