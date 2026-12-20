"""Tests for the local HTTP API."""

from fastapi.testclient import TestClient

from src.api.app import app
from src.models import MinimalSource, RagMode


class StubRetriever:
    def __init__(self, sources: list[MinimalSource] | None = None) -> None:
        self.sources = sources or []
        self.query_args: dict[str, object] | None = None
        self.closed = False

    def query(self, **kwargs: object) -> list[MinimalSource]:
        self.query_args = kwargs
        return self.sources

    def close(self) -> None:
        self.closed = True


def test_semantic_search_rejects_chunk_type_filter() -> None:
    client = TestClient(app)
    response = client.post(
        "/api/v1/rag/search",
        json={
            "query": (
                "How do you add support for a new reasoning model in vLLM"
            ),
            "k": 5,
            "mode": "semantic",
            "chunk_type": "code",
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": {
            "field": "chunk_type",
            "message": (
                "Filtering by chunk_type is not supported in semantic mode. "
                "Omit chunk_type or use lexical mode."
            ),
        }
    }


def test_search_returns_sources_and_forwards_options(monkeypatch) -> None:
    source = MinimalSource(
        file_path="src/example.py",
        first_character_index=10,
        last_character_index=30,
    )
    retriever = StubRetriever([source])
    monkeypatch.setattr(
        "src.api.routes.get_retriever",
        lambda request, mode: retriever,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/rag/search",
            json={
                "query": "reasoning model support",
                "k": 1,
                "mode": "lexical",
                "chunk_type": "code",
            },
        )

    assert response.status_code == 201
    result = response.json()
    assert result["k"] == 1
    assert result["search_results"][0]["question"] == "reasoning model support"
    assert result["search_results"][0]["retrieved_sources"] == [
        source.model_dump()
    ]
    assert retriever.query_args == {
        "query": "reasoning model support",
        "k": 1,
        "data_type": MinimalSource,
        "chunk_type": "code",
    }


def test_semantic_search_allows_omitted_chunk_type(monkeypatch) -> None:
    retriever = StubRetriever()
    monkeypatch.setattr(
        "src.api.routes.get_retriever",
        lambda request, mode: retriever,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/rag/search",
            json={
                "query": "reasoning model support",
                "k": 1,
                "mode": "semantic",
            },
        )

    assert response.status_code == 201
    assert retriever.query_args is not None
    assert retriever.query_args["chunk_type"] is None


def test_search_rejects_query_shorter_than_retriever_minimum() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/rag/search",
            json={"query": "four"},
        )

    assert response.status_code == 400
    assert response.json()["details"][0]["field"] == "query"


def test_health_and_root_routes() -> None:
    with TestClient(app, follow_redirects=False) as client:
        health = client.get("/health")
        root = client.get("/")

    assert health.status_code == 200
    assert health.json() == {"status": "healthy"}
    assert root.status_code == 307
    assert root.headers["location"] == "/docs"


def test_lifespan_closes_cached_retrievers() -> None:
    retriever = StubRetriever()

    with TestClient(app):
        app.state.retriever[RagMode.LEXICAL] = retriever

    assert retriever.closed


def test_search_rejects_malformed_json() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/rag/search",
            content='{"query":"reasoning model support","k":1,}',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json()["error"] == "Validation Error"
    assert response.json()["details"][0]["type"] == "json_invalid"
