"""Query validation and token preparation methods."""

from typing import Literal

from rank_bm25 import BM25Okapi

from src.indexing.indexing import Indexer
from src.models import Chunk, MinimalSource, RagMode
from src.vectorstore.db import VectorDatabase


class ValidationMixin:
    """Validate retrieval requests before search work starts."""

    mode: RagMode
    bm25_by_type: dict[str, BM25Okapi]
    chunks_by_type: dict[str, list[Chunk]]
    chunks_all: list[Chunk]
    vector_db: VectorDatabase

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
