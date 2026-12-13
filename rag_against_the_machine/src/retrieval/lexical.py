"""BM25 index loading and lexical retrieval methods."""

import pickle
from pathlib import Path
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from src.indexing.indexing import Indexer
from src.models import Chunk


class LexicalMixin:
    """Provide persisted BM25 loading and lexical search behavior."""

    bm25_index_file: Path
    bm25_by_type: dict[str, BM25Okapi]
    chunks_by_type: dict[str, list[Chunk]]
    bm25_all: BM25Okapi | None
    chunks_all: list[Chunk]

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
