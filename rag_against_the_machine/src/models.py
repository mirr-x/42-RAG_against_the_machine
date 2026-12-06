"""Pydantic models used by code and Markdown chunkers."""

from typing import Optional, List
from enum import Enum
import uuid

from pydantic import BaseModel, Field


class IndexingMode(str, Enum):
    """Enumeration for indexing modes."""
    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    LEXICAL = "lexical"


class MarkdownChunk(BaseModel):
    """A chunk of Markdown linked to its original file."""

    title: str
    level: int
    start_line: int
    end_line: int


class CodeChunk(BaseModel):
    """A chunk of Python code linked to its original file."""

    name: str
    type: str
    signature: str
    parent_context: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None


class Chunk(BaseModel):
    """A standardized chunk representation for Python and Markdown files."""

    id: str
    content: str
    file_path: str
    chunk_type: str
    first_character_index: int
    last_character_index: int
    metadata: MarkdownChunk | CodeChunk


class MinimalSource(BaseModel):
    """A minimal representation of a source file."""
    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSearchResults(BaseModel):
    """A minimal representation of question search results."""
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class StudentSearchResults(BaseModel):
    """A representation of a search results."""
    search_results: List[MinimalSearchResults]
    k: int


class UnansweredQuestion(BaseModel):
    """A question without a generated answer."""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with a generated answer and its sources."""
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset containing answered and unanswered questions."""
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalAnswer(MinimalSearchResults):
    """A generated answer By llm."""
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]
    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    """A representation of search results with generated answers."""
    search_results: List[MinimalAnswer]
    k: int
