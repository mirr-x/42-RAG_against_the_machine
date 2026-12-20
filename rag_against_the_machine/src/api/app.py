"""FastAPI application for the local HTTP API."""

from contextlib import asynccontextmanager
from threading import Lock
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from src.generation.generation import Generation
from src.retrieval.retriever import Retriever
from src.config import BM25_INDEX_FILE, VECTOR_INDEX_FILE, CACHE_DB_FILE

from .routes import router
from .schemas import RagMode


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator:
    """Lifespan context manager for the FastAPI application."""
    retriever: dict[RagMode, Retriever] = {}
    generation: Generation | None = None
    application.state.retriever = retriever
    application.state.generation = generation
    application.state.resource_lock = Lock()

    yield

    for retriev in application.state.retriever.values():
        retriev.close()


app = FastAPI(
    lifespan=lifespan,
    title="RAG Against the Machine",
    description="A local HTTP API for RAG against the machine.",
    version="0.9.0",
)
app.include_router(router=router, prefix="/api/v1", tags=["RAG"])


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
) -> JSONResponse:
    """Handle validation errors for incoming requests.

    Args:
        request (Request): incoming request that caused the validation error.
        exc (RequestValidationError): The validation error exception.

    Returns:
        JSONResponse: A JSON response containing the validation errors.
    """
    error = exc.errors()
    formatted_errors = [
        {
            "field": ".".join(str(loc) for loc in err["loc"] if loc != "body"),
            "message": err["msg"],
            "type": err["type"],
        }
        for err in error
    ]

    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "error": "Validation Error",
            "details": formatted_errors,
        },
    )


@app.get("/health", description="Health check endpoint.", tags=["system"])
async def health() -> dict[str, object]:
    """Return API health and local resource configuration details."""
    return {
        "status": "healthy",
        "retrieval_modes": [mode.value for mode in RagMode],
        "indexes": {
            "bm25": BM25_INDEX_FILE.exists(),
            "vector": VECTOR_INDEX_FILE.exists(),
        },
        "cache_database": {
            "configured": CACHE_DB_FILE.exists(),
        },
    }


@app.get(
    "/",
    description="Redirect to the interactive API documentation.",
    tags=["system"],
)
async def root() -> RedirectResponse:
    """ """
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    # reload on changes to the source code, useful for development
    uvicorn.run(app="src.api.app:app", host="0.0.0.0", port=8000, reload=True)
