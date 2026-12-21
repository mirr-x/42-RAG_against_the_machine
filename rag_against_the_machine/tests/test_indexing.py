"""Tests for metadata-aware BM25 indexing."""

from pathlib import Path

import json

import pytest

from src.indexing.index_lexical import build_bm25
from src.indexing.indexing import Indexer
from src.models import Chunk, CodeChunk, MarkdownChunk, RagMode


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

    build_bm25(
        chunks,
        tmp_path / "index.pkl",
        Indexer.tokenize,
        capture_documents,
    )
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
            "source",
            "source",
            "source",
            "source",
            "source",
            "heading",
            "level",
            "2",
            "installation",
            "installation",
            "installation",
            "installation",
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
            "mode": "lexical",
            "max_chunk_size": 2000,
            "source_files": indexer._scan_corpus(),
        }),
        encoding="utf-8",
    )

    def reject_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        del chunks
        del index_file
        del tokenize
        raise AssertionError("BM25 should not rebuild when sources are unchanged")

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        reject_build,
    )
    monkeypatch.setattr(
        "src.indexing.indexing.validate_bm25_index",
        lambda index_file: True,
    )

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
        json.dumps({
            "version": 2,
            "mode": "lexical",
            "max_chunk_size": 1000,
            "source_files": indexer._scan_corpus(),
        }),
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

    def capture_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        del index_file
        del tokenize
        nonlocal build_count
        build_count += 1
        assert len(chunks) == 1
        return {}

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        capture_build,
    )
    monkeypatch.setattr(
        "src.indexing.indexing.validate_bm25_index",
        lambda index_file: True,
    )

    assert indexer.build() == 1
    assert build_count == 1

    assert indexer.build() == 1
    assert build_count == 1


def test_incremental_build_rebuilds_when_mode_changes(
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
    vector_index_file = tmp_path / "vector_db"
    manifest_file = tmp_path / "index_manifest.json"
    chunk = _chunk(
        "def model():\n    return 1\n",
        CodeChunk(name="model", type="function", signature="def model()"),
        file_path="vllm/model.py",
    )
    chunks_file.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")
    index_file.write_bytes(b"existing-index")
    vector_index_file.mkdir()

    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        vector_index_file=vector_index_file,
        manifest_file=manifest_file,
        mode=RagMode.LEXICAL,
    )
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "mode": "lexical",
            "max_chunk_size": 2000,
            "source_files": indexer._scan_corpus(),
        }),
        encoding="utf-8",
    )
    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        vector_index_file=vector_index_file,
        manifest_file=manifest_file,
        mode=RagMode.SEMANTIC,
    )

    rebuilt = False

    def capture_build(
        chunks: list[Chunk],
        vector_path: Path | None,
    ) -> None:
        nonlocal rebuilt
        rebuilt = True
        assert len(chunks) == 1
        assert vector_path == vector_index_file

    monkeypatch.setattr(
        "src.indexing.indexing.build_vector_index",
        capture_build,
    )

    assert indexer.build() == 1
    assert rebuilt
    assert json.loads(manifest_file.read_text(encoding="utf-8"))["mode"] == (
        "semantic"
    )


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
            "mode": "lexical",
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

    def capture_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        del index_file
        del tokenize
        captured.extend(chunks)
        return {}

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        capture_build,
    )

    count = indexer.build()

    assert count == len(captured)
    assert changed_digest != "old-digest"
    assert {chunk.file_path for chunk in captured} == {
        "vllm/unchanged.py",
        "vllm/changed.py",
    }
    assert len([chunk for chunk in captured if chunk.file_path == "vllm/changed.py"]) > 0


def test_incremental_build_rechunks_changed_markdown_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs_root = tmp_path / "docs"
    code_root = tmp_path / "vllm"
    docs_root.mkdir()
    code_root.mkdir()
    source = docs_root / "guide.md"
    source.write_text("# New heading\nNew content.", encoding="utf-8")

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
    previous_manifest["docs/guide.md"] = "old-digest"
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "mode": "lexical",
            "max_chunk_size": 2000,
            "source_files": previous_manifest,
        }),
        encoding="utf-8",
    )
    chunks_file.write_text(
        _chunk(
            "# Old heading\nOld content.",
            MarkdownChunk(
                title="Old heading",
                level=1,
                start_line=1,
                end_line=2,
            ),
            file_path="docs/guide.md",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    captured: list[Chunk] = []

    def capture_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        del index_file
        del tokenize
        captured.extend(chunks)
        return {}

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        capture_build,
    )

    assert indexer.build() == 1
    assert captured[0].content == "# New heading\nNew content."
    assert captured[0].metadata.title == "New heading"


def test_incremental_build_adds_and_deletes_file_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    kept_source = code_root / "kept.py"
    kept_source.write_text("def kept():\n    return 1\n", encoding="utf-8")
    added_source = code_root / "added.py"
    added_source.write_text("def added():\n    return 2\n", encoding="utf-8")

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
    del previous_manifest["vllm/added.py"]
    previous_manifest["vllm/deleted.py"] = "deleted-digest"
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "mode": "lexical",
            "max_chunk_size": 2000,
            "source_files": previous_manifest,
        }),
        encoding="utf-8",
    )
    chunks_file.write_text(
        _chunk(
            "def kept():\n    return 1\n",
            CodeChunk(name="kept", type="function", signature="def kept()"),
            file_path="vllm/kept.py",
        ).model_dump_json()
        + "\n"
        + _chunk(
            "def deleted():\n    return 0\n",
            CodeChunk(
                name="deleted",
                type="function",
                signature="def deleted()",
            ),
            file_path="vllm/deleted.py",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    captured: list[Chunk] = []

    def capture_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        del index_file
        del tokenize
        captured.extend(chunks)
        return {}

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        capture_build,
    )

    assert indexer.build() == 2
    assert {chunk.file_path for chunk in captured} == {
        "vllm/kept.py",
        "vllm/added.py",
    }


def test_corrupt_manifest_triggers_full_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    (code_root / "model.py").write_text(
        "def model():\n    return 1\n",
        encoding="utf-8",
    )
    chunks_file = tmp_path / "chunks.jsonl"
    index_file = tmp_path / "bm25.pkl"
    manifest_file = tmp_path / "index_manifest.json"
    manifest_file.write_text("{broken json", encoding="utf-8")

    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        manifest_file=manifest_file,
    )
    rebuilt = False

    def capture_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        nonlocal rebuilt
        del index_file
        del tokenize
        rebuilt = True
        assert len(chunks) == 1
        return {}

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        capture_build,
    )

    assert indexer.build() == 1
    assert rebuilt


@pytest.mark.parametrize("index_contents", [None, b"corrupt"])
def test_corrupt_or_missing_bm25_index_triggers_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index_contents: bytes | None,
) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    (code_root / "model.py").write_text(
        "def model():\n    return 1\n",
        encoding="utf-8",
    )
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
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "mode": "lexical",
            "max_chunk_size": 2000,
            "source_files": indexer._scan_corpus(),
        }),
        encoding="utf-8",
    )
    chunks_file.write_text(
        _chunk(
            "def model():\n    return 1\n",
            CodeChunk(name="model", type="function", signature="def model()"),
            file_path="vllm/model.py",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    if index_contents is not None:
        index_file.write_bytes(index_contents)

    rebuilt = False

    def capture_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        nonlocal rebuilt
        del index_file
        del tokenize
        rebuilt = True
        assert len(chunks) == 1
        return {}

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        capture_build,
    )

    assert indexer.build() == 1
    assert rebuilt


def test_corrupt_vector_index_triggers_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    (code_root / "model.py").write_text(
        "def model():\n    return 1\n",
        encoding="utf-8",
    )
    chunks_file = tmp_path / "chunks.jsonl"
    index_file = tmp_path / "bm25.pkl"
    vector_index_file = tmp_path / "vector_db"
    manifest_file = tmp_path / "index_manifest.json"
    vector_index_file.mkdir()
    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        vector_index_file=vector_index_file,
        manifest_file=manifest_file,
        mode=RagMode.SEMANTIC,
    )
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "mode": "semantic",
            "max_chunk_size": 2000,
            "source_files": indexer._scan_corpus(),
        }),
        encoding="utf-8",
    )
    chunks_file.write_text(
        _chunk(
            "def model():\n    return 1\n",
            CodeChunk(name="model", type="function", signature="def model()"),
            file_path="vllm/model.py",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    rebuilt = False

    def capture_build(
        chunks: list[Chunk],
        vector_path: Path | None,
    ) -> None:
        nonlocal rebuilt
        rebuilt = True
        assert len(chunks) == 1
        assert vector_path == vector_index_file

    monkeypatch.setattr(
        "src.indexing.indexing.build_vector_index",
        capture_build,
    )

    assert indexer.build() == 1
    assert rebuilt


def test_incremental_vector_update_replaces_only_affected_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_root = tmp_path / "vllm"
    docs_root = tmp_path / "docs"
    code_root.mkdir()
    docs_root.mkdir()
    changed_source = code_root / "changed.py"
    changed_source.write_text(
        "def changed():\n    return 2\n",
        encoding="utf-8",
    )
    unchanged_source = code_root / "unchanged.py"
    unchanged_source.write_text(
        "def unchanged():\n    return 1\n",
        encoding="utf-8",
    )
    chunks_file = tmp_path / "chunks.jsonl"
    index_file = tmp_path / "bm25.pkl"
    vector_index_file = tmp_path / "vector_db"
    manifest_file = tmp_path / "index_manifest.json"
    vector_index_file.mkdir()
    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        vector_index_file=vector_index_file,
        manifest_file=manifest_file,
        mode=RagMode.SEMANTIC,
    )
    previous_manifest = indexer._scan_corpus()
    previous_manifest["vllm/changed.py"] = "old-digest"
    previous_manifest["vllm/deleted.py"] = "deleted-digest"
    manifest_file.write_text(
        json.dumps({
            "version": 2,
            "mode": "semantic",
            "max_chunk_size": 2000,
            "source_files": previous_manifest,
        }),
        encoding="utf-8",
    )
    chunks_file.write_text(
        _chunk(
            "def unchanged():\n    return 1\n",
            CodeChunk(
                name="unchanged",
                type="function",
                signature="def unchanged()",
            ),
            file_path="vllm/unchanged.py",
        ).model_dump_json()
        + "\n"
        + _chunk(
            "def changed():\n    return 0\n",
            CodeChunk(
                name="changed",
                type="function",
                signature="def changed()",
            ),
            file_path="vllm/changed.py",
        ).model_dump_json()
        + "\n"
        + _chunk(
            "def deleted():\n    return 0\n",
            CodeChunk(
                name="deleted",
                type="function",
                signature="def deleted()",
            ),
            file_path="vllm/deleted.py",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    updated_chunks: list[Chunk] = []
    affected_paths: set[str] = set()

    def capture_update(
        chunks: list[Chunk],
        vector_path: Path | None,
        file_paths: set[str],
    ) -> None:
        updated_chunks.extend(chunks)
        assert vector_path == vector_index_file
        affected_paths.update(file_paths)

    monkeypatch.setattr(
        "src.indexing.manifest.validate_vector_index",
        lambda vector_path: True,
    )
    monkeypatch.setattr(
        "src.indexing.indexing.update_vector_index",
        capture_update,
    )

    assert indexer.build() == 2
    assert [chunk.file_path for chunk in updated_chunks] == [
        "vllm/changed.py"
    ]
    assert affected_paths == {
        "vllm/changed.py",
        "vllm/deleted.py",
    }


def test_failed_index_build_does_not_update_manifest(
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
    indexer = Indexer(
        project_root=tmp_path,
        corpus_docs_root=Path("docs"),
        corpus_code_root=Path("vllm"),
        chunks_file=chunks_file,
        index_file=index_file,
        manifest_file=manifest_file,
    )
    previous_manifest = {
        "version": 2,
        "mode": "lexical",
        "max_chunk_size": 2000,
        "source_files": {"vllm/model.py": "old-digest"},
    }
    manifest_file.write_text(
        json.dumps(previous_manifest),
        encoding="utf-8",
    )
    chunks_file.write_text(
        _chunk(
            "def model():\n    return 0\n",
            CodeChunk(name="model", type="function", signature="def model()"),
            file_path="vllm/model.py",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    def fail_build(
        chunks: list[Chunk],
        index_file: Path,
        tokenize: object,
    ) -> dict[str, object]:
        del chunks
        del index_file
        del tokenize
        raise RuntimeError("index build failed")

    monkeypatch.setattr(
        "src.indexing.indexing.build_bm25",
        fail_build,
    )

    with pytest.raises(RuntimeError, match="index build failed"):
        indexer.build()

    assert json.loads(manifest_file.read_text(encoding="utf-8")) == (
        previous_manifest
    )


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
