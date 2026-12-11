"""Tests for metadata-aware BM25 indexing."""

from pathlib import Path

import json

import pytest

from src.indexing.indexing import Indexer
from src.models import Chunk, CodeChunk, MarkdownChunk


def _chunk(
    content: str,
    metadata: CodeChunk | MarkdownChunk,
    file_path: str = "source",
) -> Chunk:
    return Chunk(
        id="chunk",
        content=content,
        file_path=file_path,
        chunk_type="code" if isinstance(metadata, CodeChunk) else "markdown",
        first_character_index=0,
        last_character_index=len(content) - 1,
        metadata=metadata,
    )


def _index_documents(
    chunks: list[Chunk],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[str]]:
    documents: list[list[str]] = []

    def capture_documents(
        tokenized_documents: list[list[str]],
        *,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> object:
        del b, epsilon
        if len(documents) == 0:
            documents.extend(tokenized_documents)
        return object()

    monkeypatch.setattr(
        "src.indexing.indexing.BM25Okapi",
        capture_documents,
    )
    Indexer(
        project_root=tmp_path,
        corpus_docs_root=tmp_path,
        corpus_code_root=tmp_path,
        chunks_file=tmp_path / "chunks.jsonl",
        index_file=tmp_path / "index.pkl",
        vector_index_file=tmp_path / "vector_db",
    )._build_bm25(chunks)
    return documents


def test_bm25_document_includes_python_metadata_and_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk(
        "return value",
        CodeChunk(
            name="lookup_user",
            type="function",
            signature="def lookup_user(user_id: int)",
            parent_context="class UserStore",
        ),
    )

    documents = _index_documents([chunk], tmp_path, monkeypatch)

    assert documents == [
        [
            "source",
            "lookup_user",
            "lookup",
            "user",
            "def",
            "lookup_user",
            "lookup",
            "user",
            "user_id",
            "user",
            "id",
            "int",
            "class",
            "userstore",
            "user",
            "store",
            "return",
            "value",
        ]
    ]


def test_bm25_document_includes_markdown_heading_and_section(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk(
        "## Installation\nInstall the package.",
        MarkdownChunk(title="Installation", level=2, start_line=1, end_line=2),
    )

    documents = _index_documents([chunk], tmp_path, monkeypatch)

    assert documents == [
        [
            "heading",
            "level",
            "2",
            "installation",
            "installation",
            "install",
            "package",
        ]
    ]


def test_module_source_keeps_imports_searchable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk(
        "import pathlib\nfrom collections import Counter",
        CodeChunk(name="<module>", type="module", signature=""),
    )

    documents = _index_documents([chunk], tmp_path, monkeypatch)

    assert "pathlib" in documents[0]
    assert "collections" in documents[0]
    assert "counter" in documents[0]


def test_python_filename_is_searchable_with_underscores_normalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk(
        "return model",
        CodeChunk(name="run", type="function", signature="def run()"),
        file_path="vllm/model_runner.py",
    )

    documents = _index_documents([chunk], tmp_path, monkeypatch)

    assert "model_runner" in documents[0]
    assert "modelrunner" in documents[0]


def test_code_tokenizer_splits_camel_case_identifiers() -> None:
    assert Indexer.tokenize(
        "ModelRunner NIXLConnector",
        split_camel_case=True,
    ) == [
        "modelrunner",
        "model",
        "runner",
        "nixlconnector",
        "nixl",
        "connector",
    ]


def test_incremental_build_skips_unchanged_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    source = code_root / "model.py"
    source.write_text("def model():\n    return 1\n", encoding="utf-8")

    chunks_file = tmp_path / "chunks.jsonl"
    index_file = tmp_path / "bm25.pkl"
    manifest_file = tmp_path / "index_manifest.json"
    chunk = _chunk(
        "def model():\n    return 1\n",
        CodeChunk(name="model", type="function", signature="def model()"),
        file_path="vllm/model.py",
    )
    chunks_file.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")
    index_file.write_bytes(b"existing-index")

    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        manifest_file=manifest_file,
    )
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "max_chunk_size": 2000,
            "source_files": indexer._scan_corpus(),
        }),
        encoding="utf-8",
    )

    def reject_build(chunks: list[Chunk]) -> dict[str, object]:
        del chunks
        raise AssertionError("BM25 should not rebuild when sources are unchanged")

    monkeypatch.setattr(indexer, "_build_bm25", reject_build)

    assert indexer.build() == 1


def test_incremental_build_rechunks_when_max_chunk_size_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    source = code_root / "model.py"
    source.write_text("def model():\n    return 1\n", encoding="utf-8")

    chunks_file = tmp_path / "chunks.jsonl"
    index_file = tmp_path / "bm25.pkl"
    manifest_file = tmp_path / "index_manifest.json"
    chunk = _chunk(
        "def model():\n    return 1\n",
        CodeChunk(name="model", type="function", signature="def model()"),
        file_path="vllm/model.py",
    )
    chunks_file.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")
    index_file.write_bytes(b"existing-index")

    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        manifest_file=manifest_file,
        max_chunk_size=1000,
    )
    manifest_file.write_text(
        json.dumps(indexer._scan_corpus()),
        encoding="utf-8",
    )
    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        manifest_file=manifest_file,
        max_chunk_size=1500,
    )

    build_count = 0

    def capture_build(chunks: list[Chunk]) -> dict[str, object]:
        nonlocal build_count
        build_count += 1
        assert len(chunks) == 1
        return {}

    monkeypatch.setattr(indexer, "_build_bm25", capture_build)

    assert indexer.build() == 1
    assert build_count == 1

    assert indexer.build() == 1
    assert build_count == 1


def test_incremental_build_rechunks_only_changed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    changed_source = code_root / "changed.py"
    changed_source.write_text("def changed():\n    return 2\n", encoding="utf-8")
    unchanged_source = code_root / "unchanged.py"
    unchanged_source.write_text("def unchanged():\n    return 1\n", encoding="utf-8")

    chunks_file = tmp_path / "chunks.jsonl"
    index_file = tmp_path / "bm25.pkl"
    manifest_file = tmp_path / "index_manifest.json"
    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        manifest_file=manifest_file,
    )

    previous_manifest = indexer._scan_corpus()
    changed_digest = previous_manifest["vllm/changed.py"]
    previous_manifest["vllm/changed.py"] = "old-digest"
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "max_chunk_size": 2000,
            "source_files": previous_manifest,
        }),
        encoding="utf-8",
    )

    unchanged_chunk = _chunk(
        "def unchanged():\n    return 1\n",
        CodeChunk(name="unchanged", type="function", signature="def unchanged()"),
        file_path="vllm/unchanged.py",
    )
    old_changed_chunk = _chunk(
        "def changed():\n    return 0\n",
        CodeChunk(name="changed", type="function", signature="def changed()"),
        file_path="vllm/changed.py",
    )
    chunks_file.write_text(
        unchanged_chunk.model_dump_json() + "\n"
        + old_changed_chunk.model_dump_json() + "\n",
        encoding="utf-8",
    )

    captured: list[Chunk] = []

    def capture_build(chunks: list[Chunk]) -> dict[str, object]:
        captured.extend(chunks)
        return {}

    monkeypatch.setattr(indexer, "_build_bm25", capture_build)

    count = indexer.build()

    assert count == len(captured)
    assert changed_digest != "old-digest"
    assert {chunk.file_path for chunk in captured} == {
        "vllm/unchanged.py",
        "vllm/changed.py",
    }
    assert len([chunk for chunk in captured if chunk.file_path == "vllm/changed.py"]) > 0


def test_markdown_metadata_does_not_split_camel_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk(
        "Overview",
        MarkdownChunk(title="UserStore", level=1, start_line=1, end_line=1),
    )

    documents = _index_documents([chunk], tmp_path, monkeypatch)

    assert "userstore" in documents[0]
    assert "user" not in documents[0]
    assert "store" not in documents[0]
