"""Build and persist a BM25 index for the chunk corpus."""

import re
import pickle
import hashlib
import json
from typing import List
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.chunking.chuncking import Chunking
from src.chunking.markdown import chunk_markdown_file
from src.chunking.python import chunk_python_file
from src.embeddings.embedder import Embedder
from src.vectorstore.db import VectorDatabase
from src.models import Chunk, CodeChunk, RagMode, MarkdownChunk

TOKEN_PATTERN = re.compile(r'[A-Za-z0-9_]+')
IDENTIFIER_PART_PATTERN = re.compile(
    r'[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+'
)

USELESS_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "with",
}

MANIFEST_VERSION = 2


class Indexer:
    """Create the chunk corpus and persist a searchable BM25 index."""

    def __init__(
        self,
        project_root: Path,
        corpus_docs_root: Path,
        corpus_code_root: Path,
        chunks_file: Path,
        index_file: Path,
        vector_index_file: Path | None = None,
        manifest_file: Path | None = None,
        mode: RagMode = RagMode.LEXICAL,
        max_chunk_size: int = 2000,
    ) -> None:
        """Initialize the indexer and its input/output paths.

        Args:
            project_root (Path): Root directory of the project being indexed.
            corpus_docs_root (Path): dir containing documentation source files.
            corpus_code_root (Path): Directory containing source-code files.
            chunks_file (Path): Path where generated chunks will be saved.
            index_file (Path): Path where the BM25 index will be saved.
            mode (RagMode, optional): (LEXICAL, SEMANTIC, or HYBRID).
            max_chunk_size (int, optional): Maximum size chunk.
        """
        self.project_root = project_root
        self.corpus_docs_root = corpus_docs_root
        self.corpus_code_root = corpus_code_root
        self.chunks_file = chunks_file
        self.index_file = index_file
        self.vector_index_file = vector_index_file
        self.manifest_file = manifest_file or (
            self.chunks_file.parent / "index_manifest.json"
        )
        self.mode = mode
        self.max_chunk_size = max_chunk_size

    @staticmethod
    def tokenize(text: str, split_camel_case: bool = False) -> list[str]:
        """Tokenize content by keep related words and discard useless words"""
        tokens: list[str] = []

        for original_word in TOKEN_PATTERN.findall(text):
            word = original_word.lower()
            if word not in USELESS_WORDS:
                tokens.append(word)

            if '_' in word:
                for part in word.split("_"):
                    if part and part not in USELESS_WORDS:
                        tokens.append(part)

            if split_camel_case and any(
                char.isupper() for char in original_word
            ):
                for part in IDENTIFIER_PART_PATTERN.findall(original_word):
                    normalized_part = part.lower()
                    if (
                        normalized_part != word
                        and normalized_part not in USELESS_WORDS
                    ):
                        tokens.append(normalized_part)
        return tokens

    @staticmethod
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
            fields = [
                f"heading level {metadata.level}",
                metadata.title,
                chunk.content,
            ]
        else:
            raise TypeError(
                f"Unsupported chunk metadata type: {type(metadata).__name__}."
            )
        return " ".join(field for field in fields if field)

    def _build_bm25(self, chunks: list[Chunk]) -> dict[str, object]:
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
                self.tokenize(
                    self.build_search_document(chunk),
                    split_camel_case=chunk_type == "code",
                )
                for chunk in tqdm(
                    typed_chunks,
                    desc=f"Tokenizing {chunk_type} chunks",
                    unit=" chunk",
                    ascii="-#",
                )
            ]
            bm25_by_type[chunk_type] = BM25Okapi(
                tokenized_documents,
                b=0.3,
                epsilon=0.5,
            )

        unified_chunks = chunks
        unified_documents = [
            self.tokenize(
                self.build_search_document(chunk),
                split_camel_case=True,
            )
            for chunk in tqdm(
                unified_chunks,
                desc="Tokenizing unified chunks",
                unit=" chunk",
                ascii="-#",
            )
        ]
        bm25_all = BM25Okapi(
            unified_documents,
            b=0.3,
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
            "chunks_all": unified_chunks,
        }
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        with self.index_file.open("wb") as index_file:
            pickle.dump(
                lexical_index,
                index_file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        print(
            "LEXICAL Ingestion completed. "
            f"Indexed {len(chunks)} chunks under "
            f"'{self.index_file}'."
        )
        return lexical_index

    def _load_chunks(self) -> list[Chunk]:
        """Load and validate one JSONL chunk record per line."""
        if not self.chunks_file.is_file():
            raise FileNotFoundError(
                f"Chunks file does not exist: '{self.chunks_file}'."
            )

        chunks: list[Chunk] = []
        try:
            with self.chunks_file.open(encoding="utf-8") as chunks_file:
                for line_num, json_record in enumerate(chunks_file, start=1):
                    if not json_record.strip():
                        continue
                    try:
                        chunks.append(
                            Chunk.model_validate_json(json_record)
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid chunk at line {line_num} in "
                            f"'{self.chunks_file}': {error}"
                        ) from error
        except OSError as error:
            raise OSError(
                f"Could not read chunks file '{self.chunks_file}': {error}"
            ) from error

        if not chunks:
            raise ValueError(f"Chunks file is empty: '{self.chunks_file}'.")
        return chunks

    def _build_vector_index(self, chunks: list[Chunk]) -> None:
        """Build a vector index from the given chunks.

        Args:
            chunks (list[Chunk]): chunks to be indexed.
        """
        vector_db = VectorDatabase(db_path=str(self.vector_index_file))
        embedder = Embedder()

        texts = [self.build_search_document(chunk) for chunk in chunks]
        embeddings: List[List[float]] = embedder.embed_many(
            texts,
            show_progress_bar=True
        )

        records = [
            {
                "id": chunk.id,
                "vector": embedding,
                "content": chunk.content,
                "file_path": chunk.file_path,
                "chunk_type": chunk.chunk_type,
                "first_character_index": chunk.first_character_index,
                "last_character_index": chunk.last_character_index,
                "metadata": chunk.metadata.model_dump()
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]
        vector_db.create_table(
            table_name="chunks",
            records=records,
            mode="overwrite"
        )

    def _scan_corpus(self) -> dict[str, str]:
        """Return current corpus file paths and content hashes."""
        manifests: dict[str, str] = {}
        corpus_roots = (
            (self.project_root / self.corpus_code_root, ".py"),
            (self.project_root / self.corpus_docs_root, ".md"),
        )
        for corpus_root, suffix in corpus_roots:
            if not corpus_root.is_dir():
                raise FileNotFoundError(
                    f"Corpus directory does not exist: '{corpus_root}'."
                )
            for source_path in sorted(corpus_root.rglob(f"*{suffix}")):
                relative_path = str(source_path.relative_to(self.project_root))
                content = source_path.read_bytes()
                manifests[relative_path] = hashlib.sha256(content).hexdigest()
        return manifests

    def _load_manifest(self) -> dict[str, str]:
        """Load the previous source manifest, or return an empty manifest."""
        if not self.manifest_file.is_file():
            return {}
        try:
            data = json.loads(self.manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            message = (
                f"Could not read index manifest '{self.manifest_file}': "
                f"{error}"
            )
            raise ValueError(message) from error
        if not isinstance(data, dict):
            raise ValueError("Index manifest must contain a JSON object.")
        if data.get("version") != MANIFEST_VERSION:
            return {}
        if data.get("max_chunk_size") != self.max_chunk_size:
            return {}

        source_files = data.get("source_files")
        if not isinstance(source_files, dict) or not all(
            isinstance(path, str) and isinstance(digest, str)
            for path, digest in source_files.items()
        ):
            raise ValueError(
                "Index manifest source_files must contain string "
                "path-to-digest entries."
            )
        return source_files

    def _save_manifest(self, manifest: dict[str, str]) -> None:
        """Persist the current source manifest."""
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_file.write_text(
            json.dumps(
                {
                    "version": MANIFEST_VERSION,
                    "max_chunk_size": self.max_chunk_size,
                    "source_files": manifest,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def _indexes_exist(self) -> bool:
        """Return whether persisted indexes required by this mode exist."""
        if not self.chunks_file.is_file():
            return False
        if self.mode in (RagMode.LEXICAL, RagMode.HYBRID):
            if not self.index_file.is_file():
                return False
        if self.mode in (RagMode.SEMANTIC, RagMode.HYBRID):
            if self.vector_index_file is None:
                return False
            if not self.vector_index_file.exists():
                return False
        return True

    def _write_chunks(self, chunks: list[Chunk]) -> None:
        """Replace the JSONL chunk corpus with the provided chunks."""
        self.chunks_file.parent.mkdir(parents=True, exist_ok=True)
        with self.chunks_file.open("w", encoding="utf-8") as output_file:
            for chunk in chunks:
                json_record = chunk.model_dump_json(exclude_none=True)
                output_file.write(json_record + "\n")

    def build(self) -> int:
        """Incrementally chunk changed files and rebuild indexes."""
        current_manifest = self._scan_corpus()
        previous_manifest = self._load_manifest()

        if previous_manifest == current_manifest and self._indexes_exist():
            chunks = self._load_chunks()
            print(
                "Incremental ingestion complete. No source files changed; "
                f"using {len(chunks)} existing chunks."
            )
            return len(chunks)

        changed_files = {
            path for path, digest in current_manifest.items()
            if previous_manifest.get(path) != digest
        }
        deleted_files = set(previous_manifest) - set(current_manifest)

        if not previous_manifest or not self.chunks_file.is_file():
            Chunking(
                project_root=self.project_root,
                corpus_docs_root=self.corpus_docs_root,
                corpus_code_root=self.corpus_code_root,
                output_path=self.chunks_file,
                max_chunk_size=self.max_chunk_size,
            ).run()
        else:
            unaffected_chunks = [
                chunk for chunk in self._load_chunks()
                if chunk.file_path not in changed_files
                and chunk.file_path not in deleted_files
            ]
            affected_files = changed_files
            for relative_path in sorted(affected_files):
                source_path = self.project_root / relative_path
                if relative_path.endswith(".py"):
                    unaffected_chunks.extend(chunk_python_file(
                        project_root=self.project_root,
                        source_path=source_path,
                        corpus_root=self.corpus_code_root,
                        max_chunk_size=self.max_chunk_size,
                    ))
                elif relative_path.endswith(".md"):
                    unaffected_chunks.extend(chunk_markdown_file(
                        project_root=self.project_root,
                        source_path=source_path,
                        corpus_root=self.corpus_docs_root,
                        max_chunk_size=self.max_chunk_size,
                    ))
            self._write_chunks(unaffected_chunks)

        chunks = self._load_chunks()
        if self.mode == RagMode.LEXICAL:
            self._build_bm25(chunks)
        elif self.mode == RagMode.SEMANTIC:
            self._build_vector_index(chunks)
            print(
                "SEMANTIC Ingestion completed. "
                f"Indexed {len(chunks)} chunks under "
                f"'{self.vector_index_file}'."
            )
        elif self.mode == RagMode.HYBRID:
            self._build_bm25(chunks)
            self._build_vector_index(chunks)
            print(
                "HYBRID Ingestion completed. "
                f"Indexed {len(chunks)} chunks under "
                f"'{self.index_file}' and '{self.vector_index_file}'."
            )
        else:
            raise ValueError(f"Unsupported indexing mode: {self.mode}")

        self._save_manifest(current_manifest)
        return len(chunks)
