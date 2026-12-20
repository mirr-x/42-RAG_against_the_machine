"""Dependencies for the local HTTP API."""

from fastapi import Request

from src.config import BM25_INDEX_FILE, CACHE_DB_FILE, VECTOR_INDEX_FILE
from src.retrieval.retriever import Retriever

from .schemas import RagMode


def get_retriever(request: Request, mode: str) -> Retriever:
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
    return retriever
