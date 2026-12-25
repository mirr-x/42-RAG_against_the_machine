"""Tests for BM25 retrieval and dataset search output."""

import json
import pickle
import uuid
from pathlib import Path

import pytest
from rank_bm25 import BM25Okapi

from src.indexing.index_lexical import build_bm25
from src.indexing.indexing import Indexer
from src.models import Chunk, CodeChunk, MarkdownChunk, MinimalSource, RagMode
from src.retrieval import Retriever


def _write_index(path: Path) -> None:
    chunks = [
        Chunk(
            id="one",
            content="alpha beta",
            file_path="vllm/one.py",
            chunk_type="code",
            first_character_index=10,
            last_character_index=20,
            metadata=CodeChunk(
                name="one",
                type="function",
                signature="def one()",
            ),
        ),
        Chunk(
            id="two",
            content="gamma delta",
            file_path="vllm/two.py",
            chunk_type="code",
            first_character_index=30,
            last_character_index=40,
            metadata=CodeChunk(
                name="two",
                type="function",
                signature="def two()",
            ),
        ),
        Chunk(
            id="three",
            content="epsilon zeta",
            file_path="vllm/three.py",
            chunk_type="code",
            first_character_index=50,
            last_character_index=60,
            metadata=CodeChunk(
                name="three",
                type="function",
                signature="def three()",
            ),
        ),
    ]
    tokenized_chunks = [Indexer.tokenize(chunk.content) for chunk in chunks]
    with path.open("wb") as file:
        pickle.dump(
            {
                "version": 3,
                "algorithm": "rank-bm25",
                "bm25_by_type": {"code": BM25Okapi(tokenized_chunks)},
                "chunks_by_type": {"code": chunks},
                "bm25_all": BM25Okapi(tokenized_chunks),
                "chunks_all": chunks,
            },
            file,
        )


def _write_typed_index(path: Path) -> None:
    chunks = [
        Chunk(
            id="code",
            content="codeonly",
            file_path="vllm/code.py",
            chunk_type="code",
            first_character_index=0,
            last_character_index=7,
            metadata=CodeChunk(
                name="code_function",
                type="function",
                signature="def code_function()",
            ),
        ),
        Chunk(
            id="markdown",
            content="docsneedle",
            file_path="docs/guide.md",
            chunk_type="markdown",
            first_character_index=0,
            last_character_index=9,
            metadata=MarkdownChunk(
                title="Guide",
                level=1,
                start_line=1,
                end_line=1,
            ),
        ),
    ]
    index = build_bm25(
        chunks,
        path,
        Indexer.tokenize,
    )
    with path.open("wb") as file:
        pickle.dump(index, file)


def test_query_returns_ranked_sources_and_offsets(tmp_path: Path) -> None:
    index_path = tmp_path / "bm25.pkl"
    _write_index(index_path)

    results = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    ).query("alpha", k=1)

    assert len(results) == 1
    assert results[0].model_dump() == {
        "file_path": "vllm/one.py",
        "first_character_index": 10,
        "last_character_index": 20,
    }


def test_query_uses_cache_on_miss_and_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_path = tmp_path / "bm25.pkl"
    cache_file = tmp_path / "cache.sqlite3"
    _write_index(index_path)

    stored: dict[str, list[Chunk]] = {}

    class FakeCache:
        def get(self, key: str) -> list[Chunk] | None:
            return stored.get(key)

        def insert(self, key: str, value: list[Chunk]) -> None:
            stored[key] = value

        def close(self) -> None:
            pass

    search_calls = 0
    retriever = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
        cache_file=cache_file,
    )
    retriever.cache = FakeCache()

    def fake_lexical_search(
        query: str,
        k: int,
        chunk_type: str | None,
    ) -> list[Chunk]:
        nonlocal search_calls
        search_calls += 1
        return retriever.chunks[:k]

    monkeypatch.setattr(retriever, "_lexical_search", fake_lexical_search)

    first = retriever.query("alpha", k=1, data_type=Chunk)
    second = retriever.query("alpha", k=1, data_type=Chunk)

    assert first == second
    assert search_calls == 1
    assert len(stored) == 1


@pytest.mark.parametrize(
    ("mode", "expected_paths"),
    [
        (RagMode.LEXICAL, (True, False)),
        (RagMode.SEMANTIC, (False, True)),
        (RagMode.HYBRID, (True, True)),
    ],
)
def test_retriever_stores_mode_specific_index_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: RagMode,
    expected_paths: tuple[bool, bool],
) -> None:
    bm25_index_file = tmp_path / "bm25.pkl"
    vector_index_file = tmp_path / "vector"
    cache_file = tmp_path / "cache.sqlite3"
    bm25_index_file.touch()
    vector_index_file.mkdir()
    fingerprint_paths: list[tuple[Path | None, ...]] = []
    cache_paths: list[Path] = []

    def fake_index_fingerprint(paths: tuple[Path | None, ...]) -> bytes:
        fingerprint_paths.append(paths)
        return b"index-fingerprint"

    def fake_sql_cache(*, db_path: Path) -> object:
        cache_paths.append(db_path)
        return object()

    monkeypatch.setattr(
        Retriever,
        "_load_index",
        lambda self: ({}, {}, None, []),
    )
    monkeypatch.setattr(
        "src.retrieval.retriever.Embedder",
        lambda: object(),
    )
    monkeypatch.setattr(
        "src.retrieval.retriever.VectorDatabase",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        Indexer,
        "index_fingerprint",
        staticmethod(fake_index_fingerprint),
    )
    monkeypatch.setattr(
        "src.retrieval.retriever.SqlCache",
        fake_sql_cache,
    )
    retriever = Retriever(
        bm25_index_file=bm25_index_file,
        vector_index_file=vector_index_file,
        mode=mode,
        cache_file=cache_file,
    )

    assert retriever.cache_fingerprint == b"index-fingerprint"
    assert retriever.cache_file == cache_file
    assert cache_paths == [cache_file]
    cache_key = retriever._query_cache_key("query", 5, None)
    assert cache_key == retriever._query_cache_key("query", 5, None)
    assert cache_key != retriever._query_cache_key("other query", 5, None)
    assert fingerprint_paths == [
        (
            bm25_index_file if expected_paths[0] else None,
            vector_index_file if expected_paths[1] else None,
        )
    ]


def test_query_cache_key_changes_for_all_cache_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bm25_index_file = tmp_path / "bm25.pkl"
    _write_index(bm25_index_file)
    monkeypatch.setattr(
        Indexer,
        "index_fingerprint",
        staticmethod(lambda paths: b"fingerprint"),
    )
    retriever = Retriever(
        bm25_index_file=bm25_index_file,
        mode=RagMode.LEXICAL,
        cache_file=tmp_path / "cache.sqlite3",
    )

    base = retriever._query_cache_key("alpha", 5, None)

    assert base != retriever._query_cache_key("beta", 5, None)
    assert base != retriever._query_cache_key("alpha", 3, None)
    assert base != retriever._query_cache_key("alpha", 5, "code")

    retriever.cache_fingerprint = b"changed-fingerprint"
    assert base != retriever._query_cache_key("alpha", 5, None)


def test_query_can_restrict_results_to_code_or_markdown(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "typed-index.pkl"
    _write_typed_index(index_path)
    retriever = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    )

    code_results = retriever.query(
        "docsneedle",
        k=1,
        chunk_type="code",
    )
    markdown_results = retriever.query(
        "codeonly",
        k=1,
        chunk_type="markdown",
    )

    assert code_results[0].file_path == "vllm/code.py"
    assert markdown_results[0].file_path == "docs/guide.md"


def test_unfiltered_query_merges_typed_indexes(tmp_path: Path) -> None:
    index_path = tmp_path / "typed-index.pkl"
    _write_typed_index(index_path)

    results = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    ).query("codeonly docsneedle", k=2)

    assert {result.file_path for result in results} == {
        "vllm/code.py",
        "docs/guide.md",
    }


def test_typed_index_loading_does_not_revalidate_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_path = tmp_path / "typed-index.pkl"
    _write_typed_index(index_path)

    def reject_validation(*args: object, **kwargs: object) -> None:
        raise AssertionError("Persisted chunks should be loaded directly.")

    monkeypatch.setattr(Chunk, "model_validate", reject_validation)

    retriever = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    )

    assert len(retriever.chunks) == 2


def test_resolve_sources_maps_search_offsets_to_chunks(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "bm25.pkl"
    _write_index(index_path)

    chunks = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    ).resolve_sources(
        [
            MinimalSource(
                file_path="vllm/one.py",
                first_character_index=10,
                last_character_index=20,
            )
        ]
    )

    assert len(chunks) == 1
    assert chunks[0].id == "one"
    assert chunks[0].content == "alpha beta"


def test_resolve_sources_rejects_unknown_search_offsets(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "bm25.pkl"
    _write_index(index_path)

    with pytest.raises(ValueError, match="does not match any indexed chunk"):
        Retriever(
            bm25_index_file=index_path,
            mode=RagMode.LEXICAL,
        ).resolve_sources(
            [
                MinimalSource(
                    file_path="vllm/missing.py",
                    first_character_index=0,
                    last_character_index=10,
                )
            ]
        )


@pytest.mark.parametrize(
    ("query", "k", "error"),
    [
        ("", 1, "cannot be empty"),
        ("the and", 1, "at least one valid token"),
        ("alpha", 0, "positive integer"),
        ("alpha", 4, "greater than the number of chunks"),
    ],
)
def test_query_rejects_invalid_inputs(
    tmp_path: Path,
    query: str,
    k: int,
    error: str,
) -> None:
    index_path = tmp_path / "bm25.pkl"
    _write_index(index_path)

    with pytest.raises(ValueError, match=error):
        Retriever(
            bm25_index_file=index_path,
            mode=RagMode.LEXICAL,
        ).query(query, k)


def test_query_rejects_missing_index(tmp_path: Path) -> None:
    with pytest.raises(
        FileNotFoundError,
        match=r"Index file not found: .*Build it first with",
    ):
        Retriever(
            bm25_index_file=tmp_path / "missing.pkl",
            mode=RagMode.LEXICAL,
        ).query("alpha")


def test_query_accepts_k_larger_than_twenty_five(tmp_path: Path) -> None:
    index_path = tmp_path / "bm25.pkl"
    chunks = [
        Chunk(
            id=str(index),
            content=f"term{index}",
            file_path=f"vllm/file{index}.py",
            chunk_type="code",
            first_character_index=0,
            last_character_index=5,
            metadata=CodeChunk(
                name=f"function{index}",
                type="function",
                signature=f"def function{index}():",
            ),
        )
        for index in range(30)
    ]
    tokenized_chunks = [Indexer.tokenize(chunk.content) for chunk in chunks]
    with index_path.open("wb") as file:
        pickle.dump(
            {
                "version": 3,
                "algorithm": "rank-bm25",
                "bm25_by_type": {"code": BM25Okapi(tokenized_chunks)},
                "chunks_by_type": {"code": chunks},
                "bm25_all": BM25Okapi(tokenized_chunks),
                "chunks_all": chunks,
            },
            file,
        )

    results = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    ).query("term10", k=30)

    assert len(results) == 30


def test_query_batch_preserves_ids_and_saves_json(tmp_path: Path) -> None:
    index_path = tmp_path / "bm25.pkl"
    _write_index(index_path)
    dataset_path = tmp_path / "dataset.json"
    question_id = str(uuid.uuid4())
    dataset_path.write_text(
        json.dumps(
            {
                "rag_questions": [
                    {
                        "question_id": question_id,
                        "question": "alpha",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result_path = Retriever(
        bm25_index_file=index_path,
        mode=RagMode.LEXICAL,
    ).query_batch(
        dataset_path,
        tmp_path / "results",
        k=1,
    )

    output = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_path.name == dataset_path.name
    assert output["k"] == 1
    assert output["search_results"][0]["question_id"] == question_id
    assert output["search_results"][0]["retrieved_sources"][0][
        "file_path"
    ] == "vllm/one.py"


def test_weighted_reciprocal_rank_fusion() -> None:
    lex_chunk = Chunk(
        id="lex",
        content="lexical result",
        file_path="docs/lex.md",
        chunk_type="markdown",
        first_character_index=0,
        last_character_index=10,
        metadata=MarkdownChunk(title="Lex", level=1, start_line=1, end_line=1),
    )
    sem_chunk = Chunk(
        id="sem",
        content="semantic result",
        file_path="docs/sem.md",
        chunk_type="markdown",
        first_character_index=0,
        last_character_index=10,
        metadata=MarkdownChunk(title="Sem", level=1, start_line=1, end_line=1),
    )

    ranked = Retriever._reciprocal_rank_fusion(
        [[lex_chunk], [sem_chunk]],
        k=2,
    )

    assert [chunk.id for chunk in ranked] == ["lex", "sem"]


def test_markdown_search_uses_pseudo_relevance_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        Chunk(
            id="one",
            content="OpenAI server reranking API response",
            file_path="docs/serving/openai.md",
            chunk_type="markdown",
            first_character_index=0,
            last_character_index=35,
            metadata=MarkdownChunk(title="OpenAI", level=1, start_line=1, end_line=1),
        ),
        Chunk(
            id="two",
            content="model deployment configuration",
            file_path="docs/deploy.md",
            chunk_type="markdown",
            first_character_index=0,
            last_character_index=30,
            metadata=MarkdownChunk(title="Deploy", level=1, start_line=1, end_line=1),
        ),
    ]
    tokenized = [Indexer.tokenize(chunk.content, True) for chunk in chunks]
    bm25 = BM25Okapi(tokenized)
    retriever = Retriever.__new__(Retriever)
    retriever.bm25_all = bm25
    retriever.chunks_all = chunks
    retriever.bm25_by_type = {"markdown": bm25}
    retriever.chunks_by_type = {"markdown": chunks}

    called = False
    original = retriever._pseudo_relevance_feedback

    def tracked(*args: object, **kwargs: object) -> list[int]:
        nonlocal called
        called = True
        return original(*args, **kwargs)

    monkeypatch.setattr(retriever, "_pseudo_relevance_feedback", tracked)
    results = retriever._lexical_search("reranking API", 1, "markdown")

    assert called is True
    assert results[0].id == "one"


def test_query_batch_infers_docs_and_code_chunk_types(tmp_path: Path) -> None:
    retriever = Retriever.__new__(Retriever)
    retriever.mode = RagMode.HYBRID
    seen: list[str | None] = []

    def fake_query(
        query: str,
        k: int,
        data_type: object,
        chunk_type: str | None,
    ) -> list[MinimalSource]:
        seen.append(chunk_type)
        return []

    retriever.query = fake_query  # type: ignore[method-assign]

    for dataset_name, expected in (
        ("dataset_docs_private.json", "markdown"),
        ("dataset_code_private.json", "code"),
    ):
        dataset_path = tmp_path / dataset_name
        dataset_path.write_text(
            json.dumps({
                "rag_questions": [{"question_id": "q", "question": "alpha"}]
            }),
            encoding="utf-8",
        )
        retriever.query_batch(
            dataset_path,
            tmp_path / "results",
            k=1,
        )
        assert seen[-1] == expected


