"""Dependencies for the local HTTP API."""

from fastapi import Request
from typing import cast

from src.config import BM25_INDEX_FILE, CACHE_DB_FILE, VECTOR_INDEX_FILE
from src.retrieval.retriever import Retriever
from src.generation.generation import Generation
from src.generation.llm import LLM

from .schemas import RagMode


def get_retriever(request: Request, mode: str) -> Retriever:
    """Return the retriever for the requested RAG mode.

    Args:
        request (Request): The FastAPI application request.
        mode (str): The RAG mode used to select or create a retriever.

    Returns:
        Retriever: The cached retriever for the requested mode.
    """
    retrievers = request.app.state.retriever
    with request.app.state.resource_lock:
        retriever = retrievers.get(mode)
        if retriever is None:
            retriever = Retriever(
                bm25_index_file=BM25_INDEX_FILE,
                vector_index_file=VECTOR_INDEX_FILE,
                mode=RagMode(mode),
                cache_file=CACHE_DB_FILE,
            )
            retrievers[mode] = retriever
    return cast(Retriever, retriever)


def get_generation(request: Request) -> Generation:
    """Return the shared generation resource.

    Args:
        request (Request): The FastAPI application request.
        mode (str): The requested RAG mode. Reserved for future mode-specific
            generation resources and currently unused.

    Returns:
        Generation: The cached generation resource for answer generation.
    """
    generation = request.app.state.generation
    with request.app.state.resource_lock:
        if generation is None:
            generation = Generation(
                llm=LLM(model_name="Qwen/Qwen3-0.6B")
            )
            request.app.state.generation = generation
    return cast(Generation, generation)
