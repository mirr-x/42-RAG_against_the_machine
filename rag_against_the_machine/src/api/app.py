""" FastAPI application for the local HTTP API. """

from fastapi import FastAPI
from contextlib import asynccontextmanager
from fastapi.responses import RedirectResponse

from src.config import (
    BM25_INDEX_FILE,
    VECTOR_INDEX_FILE,
    CACHE_DB_FILE
)
from src.retrieval.retriever import Retriever

@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Lifespan context manager for the FastAPI application. """
    retriever = Retriever(
        bm25_index_file=BM25_INDEX_FILE,
        vector_index_file=VECTOR_INDEX_FILE,
        mode=mode_enum,
        cache_file=CACHE_DB_FILE,
    )
    yield
    # Perform any shutdown tasks here

app = FastAPI(
    title="RAG Against the Machine",
    description="A local HTTP API for RAG against the machine.",
    version="0.9.0"
)

@app.get('/health', description="Health check endpoint.", tags=["system"])
async def health():
    return {"status": "healthy"}

@app.get("/", description="Redirect to the interactive API documentation.", tags=["system"])
async def root():
    return RedirectResponse(url='/docs')

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app=app,
        host='0.0.0.0',
        port=8000
    )