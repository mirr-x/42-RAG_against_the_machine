# Bonus 5: Add a Local HTTP API

!!! warning "Historical implementation walkthrough"
    This tutorial describes an earlier bonus design. Use
    [HTTP API Reference](../../../reference/http-api.md) for the current
    routes, fields, and status codes.

> [Open the beatfull interactive HTML version](https://docs-xi-sooty-39.vercel.app/http_api_bonus-5)

This plan adds a small local HTTP API that exposes the existing retrieval and
answer-generation pipeline to clients other than the CLI.

The API should reuse the existing `Retriever`, `Generation`, Pydantic models,
and configuration. It should not duplicate retrieval or answer-generation
logic.

## What You Will Build

- `POST /search` for retrieval-only requests
- `POST /answer` for retrieval and answer generation
- `GET /health` for service and index status
- FastAPI application startup and shutdown lifecycle
- Pydantic request validation
- API tests and README examples

## Step 1: Add Dependencies

Use uv to add FastAPI and uvicorn:

```bash
uv add fastapi uvicorn
```

FastAPI provides request validation and JSON responses. Uvicorn runs the local
ASGI server.

## Step 2: Add API Request Models

Add request models to `src/models.py`.

`SearchRequest` should contain:

- `query: str`
- `k: int = 5`
- `mode: RagMode = RagMode.LEXICAL`
- `chunk_type: Literal["code", "markdown"] | None = None`

`AnswerRequest` should contain:

- `question: str`
- `k: int = 5`
- `mode: RagMode = RagMode.LEXICAL`
- `context: Literal["code", "markdown"] | None = None`

Reuse these existing response models:

- `StudentSearchResults`
- `MinimalAnswer`

API request and response structures should remain Pydantic-validated.

## Step 3: Create the API Module

Create `src/api/app.py`.

The module should:

- Create the FastAPI application.
- Initialize shared application resources.
- Close shared resources during shutdown.
- Import the existing project configuration.
- Use the existing `Retriever`, `Generation`, and `LLM` classes.

Do not create a retriever or load the language model for every request.
Retriever and model instances should be reused when the application remains
running.

## Step 4: Implement the Search Endpoint

Add:

```http
POST /search
```

Request example:

```json
{
  "query": "How does the OpenAI server work?",
  "k": 5,
  "mode": "lexical",
  "chunk_type": null
}
```

Implementation flow:

1. Validate `SearchRequest`.
2. Select the requested `RagMode`.
3. Reuse or create the matching `Retriever`.
4. Call `query()` with `MinimalSource` as the output type.
5. Build `StudentSearchResults`.
6. Return it as JSON.

The cache key and cache lookup remain inside `Retriever.query()`.

## Step 5: Implement the Answer Endpoint

Add:

```http
POST /answer
```

Request example:

```json
{
  "question": "How does the OpenAI server work?",
  "k": 5,
  "mode": "lexical",
  "context": null
}
```

Implementation flow:

1. Validate `AnswerRequest`.
2. Reuse or create the matching `Retriever`.
3. Retrieve `Chunk` objects with `query()`.
4. Pass them to `Generation.generate()`.
5. Return the existing `MinimalAnswer` model.

The answer endpoint should not reimplement generation prompts or response
validation.

## Step 6: Implement Health Checking

Add:

```http
GET /health
```

The response should report whether required resources are available and
configured. It may include:

- API status
- Available retrieval modes
- BM25 index existence
- Vector index existence
- Cache database configuration

Health checking must not load the language model or perform a search.

## Step 7: Add HTTP Error Handling

Use FastAPI status codes that match the failure:

- `422`: invalid Pydantic request or invalid `k`
- `404`: missing index or resource
- `400`: unsupported mode or incompatible chunk type
- `503`: model, index, or required service unavailable
- `500`: unexpected generation or server error

Do not expose internal stack traces or database paths as response details.

Use clear error messages, such as:

- `"Index file not found"`
- `"Vector index not configured"`
- `"k must be a positive integer"`
- `"Unsupported retrieval mode"`

## Step 8: Manage Shared Resources

- Reuse retrievers by retrieval mode.
- Reuse the local language model across answer requests.
- Keep SQLite cache connections scoped to the application or retriever.
- Close retrievers, cache connections, and model resources during shutdown.
- Do not store mutable request state in global variables.
- Return cache hits and misses using the existing `Retriever` cache path.

Semantic and hybrid modes may require more memory and startup time. They should
not be initialized unless needed.

## Step 9: Add a Server Entry Point

Add a `serve` method to `CLI`:

```python
def serve(
    self,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Serve the RAG API locally."""
```

The method should run:

```python
uvicorn.run(
    "src.api.app:app",
    host=host,
    port=port,
)
```

Add a Makefile target:

```make
api:
	uv run python -m src serve
```

The exact module entry point must match the project’s existing `Fire` setup.

## Step 10: Add Tests

Create `tests/test_api.py` and use FastAPI's test client.

Tests should cover:

- Search endpoint success
- Answer endpoint success
- Invalid mode
- Invalid `k`
- Invalid chunk type
- Missing BM25 index
- Missing vector index
- Generation failure
- Cache hit across repeated API requests
- Resource cleanup during application shutdown

Mock `Retriever` and `Generation` in endpoint tests. Test Pydantic validation
and HTTP status codes independently from model generation.

## Step 11: Document Usage

Update `README.md` with:

```bash
uv run python -m src serve --host 127.0.0.1 --port 8000
```

Search example:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does the OpenAI server work?",
    "k": 5,
    "mode": "lexical"
  }'
```

Answer example:

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does the OpenAI server work?",
    "k": 5,
    "mode": "lexical"
  }'
```

## Completion Checklist

- FastAPI and uvicorn are installed with uv.
- Pydantic search and answer requests are defined.
- `/search`, `/answer`, and `/health` endpoints work.
- The API reuses retrieval, generation, and cache code.
- Invalid requests return clear HTTP status codes.
- Shared resources are cleaned up at shutdown.
- API tests pass.
- README examples are included.
- The system can be driven through HTTP instead of only through the CLI.