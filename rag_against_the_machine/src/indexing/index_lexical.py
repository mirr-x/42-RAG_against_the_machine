"""Build and persist lexical BM25 indexes."""

import pickle
from collections.abc import Callable
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.models import Chunk, CodeChunk, MarkdownChunk


def validate_bm25_index(index_file: Path) -> bool:
    """Return whether a persisted BM25 index is structurally valid."""
    try:
        with index_file.open("rb") as persisted_index:
            lexical_index = pickle.load(persisted_index)
        if not isinstance(lexical_index, dict):
            return False

        bm25_by_type = lexical_index.get("bm25_by_type")
        chunks_by_type = lexical_index.get("chunks_by_type")
        bm25_all = lexical_index.get("bm25_all")
        chunks_all = lexical_index.get("chunks_all")
        if (
            not isinstance(bm25_by_type, dict)
            or not isinstance(chunks_by_type, dict)
            or set(bm25_by_type) != set(chunks_by_type)
            or not set(bm25_by_type).issubset({"code", "markdown"})
            or not isinstance(bm25_all, BM25Okapi)
            or not isinstance(chunks_all, list)
            or bm25_all.corpus_size != len(chunks_all)
        ):
            return False
        return all(
            isinstance(index, BM25Okapi)
            and index.corpus_size == len(chunks_by_type[chunk_type])
            for chunk_type, index in bm25_by_type.items()
        )
    except (
        EOFError,
        OSError,
        pickle.PickleError,
        TypeError,
        ValueError,
    ):
        return False


def build_search_document(chunk: Chunk) -> str:
    """Include searchable metadata alongside each chunk's source text."""
    metadata = chunk.metadata
    if isinstance(metadata, CodeChunk):
        filename = Path(chunk.file_path).stem
        fields = [
            filename,
            filename.replace("_", "") if "_" in filename else "",
            metadata.name,
            metadata.signature,
            metadata.parent_context or "",
            chunk.content,
        ]
    elif isinstance(metadata, MarkdownChunk):
        path = Path(chunk.file_path)
        filename = path.stem
        path_parts = " ".join(path.with_suffix("").parts)
        filename_without_underscore = (
            filename.replace("_", "") if "_" in filename else ""
        )
        fields = [
            path_parts,
            path_parts,
            filename,
            filename,
            filename,
            filename_without_underscore,
            f"heading level {metadata.level}",
            metadata.title,
            metadata.title,
            metadata.title,
            metadata.title,
            metadata.title,
            chunk.content,
        ]
    else:
        raise TypeError(
            f"Unsupported chunk metadata type: {type(metadata).__name__}."
        )
    return " ".join(field for field in fields if field)


def build_bm25(
    chunks: list[Chunk],
    index_file: Path,
    tokenize: Callable[[str, bool], list[str]],
    bm25_factory: Callable[..., BM25Okapi] = BM25Okapi,
) -> dict[str, object]:
    """Build, persist, and return typed BM25 indexes."""
    chunks_by_type: dict[str, list[Chunk]] = {
        "code": [],
        "markdown": [],
    }
    for chunk in chunks:
        if isinstance(chunk.metadata, CodeChunk):
            chunks_by_type["code"].append(chunk)
        elif isinstance(chunk.metadata, MarkdownChunk):
            chunks_by_type["markdown"].append(chunk)
        else:
            raise TypeError(
                "Unsupported chunk metadata type: "
                f"{type(chunk.metadata).__name__}."
            )

    bm25_by_type: dict[str, BM25Okapi] = {}
    for chunk_type, typed_chunks in chunks_by_type.items():
        if not typed_chunks:
            continue
        tokenized_documents = [
            tokenize(
                build_search_document(chunk),
                chunk_type == "code",
            )
            for chunk in tqdm(
                typed_chunks,
                desc=f"Tokenizing {chunk_type} chunks",
                unit=" chunk",
                ascii="-#",
            )
        ]
        bm25_by_type[chunk_type] = bm25_factory(
            tokenized_documents,
            b=0.75 if chunk_type == "markdown" else 0.3,
            epsilon=0.5,
        )

    unified_documents = [
        tokenize(build_search_document(chunk), True)
        for chunk in tqdm(
            chunks,
            desc="Tokenizing unified chunks",
            unit=" chunk",
            ascii="-#",
        )
    ]
    bm25_all = bm25_factory(
        unified_documents,
        b=0.75,
        epsilon=0.5,
    )

    lexical_index = {
        "version": 3,
        "algorithm": "rank-bm25",
        "bm25_by_type": bm25_by_type,
        "chunks_by_type": {
            chunk_type: typed_chunks
            for chunk_type, typed_chunks in chunks_by_type.items()
            if typed_chunks
        },
        "bm25_all": bm25_all,
        "chunks_all": chunks,
    }
    index_file.parent.mkdir(parents=True, exist_ok=True)
    with index_file.open("wb") as persisted_index:
        pickle.dump(
            lexical_index,
            persisted_index,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print(
        "LEXICAL Ingestion completed. "
        f"Indexed {len(chunks)} chunks under '{index_file}'."
    )
    return lexical_index
