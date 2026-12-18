""" FastAPI application for the local HTTP API. """

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Lifespan context manager for the FastAPI application. """
    # Perform any startup tasks here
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