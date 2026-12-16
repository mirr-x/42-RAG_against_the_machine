"""Coordinate incremental corpus indexing."""

import json
import re
from hashlib import sha256
from pathlib import Path

from src.chunking.chuncking import Chunking
from src.chunking.markdown import chunk_markdown_file
from src.chunking.python import chunk_python_file
from src.models import RagMode

from .index_lexical import build_bm25, validate_bm25_index
from .index_vector import (
    build_vector_index,
    update_vector_index,
    validate_vector_index,
)
from .manifest import get_manifest_changes, load_manifest, save_manifest
from .utilities_chunks import load_chunks, write_chunks

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")
IDENTIFIER_PART_PATTERN = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+"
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


class Indexer:
    """Create and incrementally update persisted search indexes."""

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
        """Initialize the indexer and its input/output paths."""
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
    def index_fingerprint(paths: tuple[Path | None, ...]) -> bytes:
        state = []

        for path in paths:
            if path is None:
                continue

            if not path.exists():
                state.append({
                    "path": str(path),
                    "last_changed": -1,
                    "metadata_change_time": -1,
                    "size": -1,
                })
                continue

            if path.is_file():
                files = [path]
            else:
                files = sorted(f for f in path.rglob("*") if f.is_file())

            for file in files:
                stat = file.stat()
                state.append({
                    "path": str(file.resolve()),
                    "last_changed": stat.st_mtime_ns,
                    "metadata_change_time": stat.st_ctime_ns,
                    "size": stat.st_size,
                })

        state_json = json.dumps(state, separators=(",", ":"), sort_keys=True)
        return state_json.encode("utf-8")

    @staticmethod
    def tokenize(text: str, split_camel_case: bool = False) -> list[str]:
        """Tokenize text, keeping related words and discarding stop words."""
        tokens: list[str] = []
        for original_word in TOKEN_PATTERN.findall(text):
            word = original_word.lower()
            if word not in USELESS_WORDS:
                tokens.append(word)

            if "_" in word:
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
                relative_path = str(
                    source_path.relative_to(self.project_root)
                )
                content = source_path.read_bytes()
                manifests[relative_path] = sha256(
                    content
                ).hexdigest()
        return manifests

    def _indexes_exist(self) -> bool:
        """Return whether persisted indexes required by this mode exist."""
        if not self.chunks_file.is_file():
            return False
        if self.mode in (RagMode.LEXICAL, RagMode.HYBRID):
            if not validate_bm25_index(self.index_file):
                return False
        if self.mode in (RagMode.SEMANTIC, RagMode.HYBRID):
            if self.vector_index_file is None:
                return False
            if not validate_vector_index(self.vector_index_file):
                return False
        return True

    def build(self) -> int:
        """Incrementally chunk changed files and rebuild indexes."""
        current_manifest = self._scan_corpus()
        previous_manifest = load_manifest(
            self.manifest_file,
            self.mode,
            self.max_chunk_size,
        )

        if previous_manifest == current_manifest and self._indexes_exist():
            chunks = load_chunks(self.chunks_file)
            print(
                "Incremental ingestion complete. No source files changed; "
                f"using {len(chunks)} existing chunks."
            )
            return len(chunks)

        manifest_changes = get_manifest_changes(
            current_manifest,
            previous_manifest,
            self.chunks_file,
            self.mode,
            self.vector_index_file,
        )
        changed_files = manifest_changes.changed_files
        affected_files = manifest_changes.affected_files
        full_chunk_rebuild = manifest_changes.full_chunk_rebuild
        full_vector_rebuild = manifest_changes.full_vector_rebuild

        if full_chunk_rebuild:
            chunks = Chunking(
                project_root=self.project_root,
                corpus_docs_root=self.corpus_docs_root,
                corpus_code_root=self.corpus_code_root,
                output_path=self.chunks_file,
                max_chunk_size=self.max_chunk_size,
            ).run()
        else:
            unaffected_chunks = list(
                filter(
                    lambda c: c.file_path not in affected_files,
                    load_chunks(self.chunks_file)
                )
            )
            for relative_path in sorted(changed_files):
                source_path = self.project_root / relative_path
                if relative_path.endswith(".py"):
                    unaffected_chunks.extend(
                        chunk_python_file(
                            project_root=self.project_root,
                            source_path=source_path,
                            corpus_root=self.corpus_code_root,
                            max_chunk_size=self.max_chunk_size,
                        )
                    )
                elif relative_path.endswith(".md"):
                    unaffected_chunks.extend(
                        chunk_markdown_file(
                            project_root=self.project_root,
                            source_path=source_path,
                            corpus_root=self.corpus_docs_root,
                            max_chunk_size=self.max_chunk_size,
                        )
                    )
            write_chunks(self.chunks_file, unaffected_chunks)
            chunks = unaffected_chunks

        if not chunks:
            raise ValueError(f"Chunks file is empty: '{self.chunks_file}'.")

        if self.mode == RagMode.LEXICAL:
            build_bm25(
                chunks,
                self.index_file,
                self.tokenize,
            )
        elif self.mode == RagMode.SEMANTIC:
            if full_vector_rebuild:
                build_vector_index(chunks, self.vector_index_file)
            else:
                update_vector_index(
                    list(
                        filter(
                            lambda chunk: chunk.file_path in changed_files,
                            chunks,
                        )
                    ),
                    self.vector_index_file,
                    affected_files,
                )
            print(
                "SEMANTIC Ingestion completed. "
                f"Indexed {len(chunks)} chunks under "
                f"'{self.vector_index_file}'."
            )
        elif self.mode == RagMode.HYBRID:
            build_bm25(
                chunks,
                self.index_file,
                self.tokenize,
            )
            if full_vector_rebuild:
                build_vector_index(chunks, self.vector_index_file)
            else:
                update_vector_index(
                    list(
                        filter(
                            lambda chunk: chunk.file_path in changed_files,
                            chunks,
                        )
                    ),
                    self.vector_index_file,
                    affected_files,
                )
            print(
                "HYBRID Ingestion completed. "
                f"Indexed {len(chunks)} chunks under "
                f"'{self.index_file}' and '{self.vector_index_file}'."
            )
        else:
            raise ValueError(f"Unsupported indexing mode: {self.mode}")

        save_manifest(
            self.manifest_file,
            current_manifest,
            self.mode,
            self.max_chunk_size,
        )
        return len(chunks)
