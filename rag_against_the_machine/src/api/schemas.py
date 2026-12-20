"""Pydantic request schemas for the local HTTP API."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagMode,
    StudentSearchResults,
)

__all__ = [
    "MinimalAnswer",
    "MinimalSearchResults",
    "RagMode",
    "StudentSearchResults"
]


class SearchRequest(BaseModel):
    """A request for retrieval-only search."""

    query: Annotated[str, Field(min_length=5, max_length=400)]
    k: Annotated[int, Field(gt=0, le=25)] = 5
    mode: RagMode = RagMode.LEXICAL
    chunk_type: Literal["code", "markdown"] | None = None


class AnswerRequest(BaseModel):
    """A request for llm RAG answer generation."""

    query: Annotated[str, Field(min_length=5, max_length=400)]
    k: Annotated[int, Field(gt=0, le=25)] = 5
    mode: RagMode = RagMode.LEXICAL
    chunk_type: Literal["code", "markdown"] | None = None
