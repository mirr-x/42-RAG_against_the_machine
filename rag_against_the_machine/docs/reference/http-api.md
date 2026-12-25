# HTTP API Reference

The local FastAPI service exposes retrieval and answer generation.

## Start the server

```bash
uv run python -m src.api.app
```

The server listens on `http://localhost:8000`.

- Swagger UI: `http://localhost:8000/docs`
- OpenAPI: `http://localhost:8000/openapi.json`
- Health: `http://localhost:8000/health`

## Search

```http
POST /api/v1/rag/search
```

```json
{
  "query": "How does the OpenAI server work?",
  "k": 5,
  "mode": "lexical",
  "chunk_type": "markdown"
}
```

## Answer

```http
POST /api/v1/rag/answer
```

The answer request uses `query`, `k`, `mode`, and optional `chunk_type`.

```json
{
  "query": "How does the OpenAI server work?",
  "k": 5,
  "mode": "lexical",
  "chunk_type": null
}
```

## Health

`GET /health` reports the service status, retrieval modes, index existence, and
cache database configuration.

## Request rules

| Field | Default | Rules |
|---|---:|---|
| `query` | required | 5 to 400 characters |
| `k` | `5` | 1 to 25 |
| `mode` | `lexical` | `lexical`, `semantic`, or `hybrid` |
| `chunk_type` | `null` | `code` or `markdown`; rejected for semantic mode |

Successful search and answer requests return `201`. Invalid request data
returns `400`, missing index files or resources return `404`, and unexpected
processing failures return `500`.
