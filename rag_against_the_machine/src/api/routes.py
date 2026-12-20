"""Routes for the local HTTP API."""

import uuid

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from src.models import MinimalSource, Chunk

from .dependencies import get_retriever, get_generation
from .schemas import (
    MinimalSearchResults,
    RagMode,
    SearchRequest,
    StudentSearchResults,
    AnswerRequest,
)

router = APIRouter(prefix="/rag")


@router.post('/search', status_code=status.HTTP_201_CREATED)
async def search(payload: SearchRequest, request: Request) -> JSONResponse:
    """Search the indexed content using the requested retrieval mode.

    Args:
        payload (SearchRequest): Search parameters, including the query, mode,
            result count, and optional chunk type.
        request (Request): FastAPI request containing application dependencies.

    Returns:
        list[MinimalSource]: Ranked source results matching the search query.
    """
    if payload.mode == RagMode.SEMANTIC and payload.chunk_type is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "field": "chunk_type",
                "message": (
                    "Filtering by chunk_type is not supported in semantic "
                    "mode. Omit chunk_type or use lexical mode."
                ),
            },
        )

    try:
        retriever = get_retriever(request, payload.mode)
        result = retriever.query(
            query=payload.query,
            k=payload.k,
            data_type=MinimalSource,
            chunk_type=payload.chunk_type,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        ) from exc
    output = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id=str(uuid.uuid4()),
                question=payload.query,
                retrieved_sources=result,
            )
        ],
        k=payload.k,
    )
    return JSONResponse(
        content=output.model_dump(),
        status_code=status.HTTP_201_CREATED,
    )


@router.post('/answer', status_code=status.HTTP_201_CREATED)
async def answer(payload: AnswerRequest, request: Request) -> JSONResponse:
    """Generate an answer to a query using the requested retrieval mode.

    Args:
        payload (AnswerRequest): Answer parameters, including the query, mode,
            result count, and optional chunk type.
        request (Request): FastAPI request containing application dependencies.

    Returns:
        dict: A dictionary with the generated answer and related metadata.
    """
    if payload.mode == RagMode.SEMANTIC and payload.chunk_type is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "field": "chunk_type",
                "message": (
                    "Filtering by chunk_type is not supported in semantic "
                    "mode. Omit chunk_type or use lexical mode."
                ),
            },
        )

    try:
        retriever = get_retriever(request, payload.mode)
        results = retriever.query(
            query=payload.query,
            k=payload.k,
            data_type=Chunk,
            chunk_type=payload.chunk_type,
        )
        generation = get_generation(request)
        answer = generation.generate(
            question=payload.query,
            retrieved_sources=results,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc)
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        ) from exc
    return JSONResponse(
        content=answer.model_dump(),
        status_code=status.HTTP_201_CREATED,
    )
