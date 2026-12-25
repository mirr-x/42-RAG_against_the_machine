# HTTP API Reference

The local FastAPI service exposes retrieval and answer generation. Start it from
the project root:

```bash
uv run python -m src.api.app
```

The server listens on `http://localhost:8000`.

- Interactive Swagger reference: [`/docs`](http://localhost:8000/docs)
- OpenAPI schema: [`/openapi.json`](http://localhost:8000/openapi.json)
- Health check: [`/health`](http://localhost:8000/health)

The interactive links are available while the local API server is running.

## Endpoints

### `POST /api/v1/rag/search`

Search indexed chunks and return source paths and character offsets.

```json
{
  "query": "How does the OpenAI server work?",
  "k": 5,
  "mode": "lexical",
  "chunk_type": "markdown"
}
```

### `POST /api/v1/rag/answer`

Retrieve context and generate an answer. It accepts the same request fields as
`/search` and returns a result containing the question, retrieved sources, and
answer.

```json
{
  "query": "How does the OpenAI server work?",
  "k": 5,
  "mode": "lexical",
  "chunk_type": "markdown"
}
```

### `GET /health`

Returns service health, available retrieval modes, whether the BM25 and vector
indexes exist, and whether the cache database is configured.

## Request Fields

| Field | Type | Default | Rules |
|---|---|---|---|
| `query` | string | required | 5 to 400 characters |
| `k` | integer | `5` | 1 to 25 |
| `mode` | string | `lexical` | `lexical`, `semantic`, or `hybrid` |
| `chunk_type` | string or null | `null` | `code` or `markdown`; not supported in semantic mode |

## Responses and Errors

Successful search and answer requests return HTTP `201`. Invalid request data
returns HTTP `400`. A semantic request with `chunk_type` also returns `400`;
omit the field or choose lexical or hybrid mode. A missing index returns
`404`. Other request-processing failures return `500`.

The root path `/` redirects to `/docs`. The application keeps retrievers alive
for the service lifetime and closes them during shutdown.

## Related Documentation

- [Caching tutorial](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/4-bonus_caching)
- [Embeddings and semantic search overview](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/PLAN)
- [HTTP API implementation tutorial](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/5-bonus_http_api)
