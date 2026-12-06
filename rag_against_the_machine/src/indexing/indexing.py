"""Build and persist a BM25 index for the chunk corpus."""

import re
import pickle
from typing import List
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.chunking.chuncking import Chunking
from src.embeddings.embedder import Embedder
from src.vectorstore.db import VectorDatabase
from src.models import Chunk, CodeChunk, IndexingMode, MarkdownChunk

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


class Indexer:
    """Create the chunk corpus and persist a searchable BM25 index."""

    def __init__(
        self,
        project_root: Path,
        corpus_docs_root: Path,
        corpus_code_root: Path,
        chunks_file: Path,
        index_file: Path,
        vector_index_file: Path,
        mode: IndexingMode = IndexingMode.HYBRID,
        max_chunk_size: int = 2000,
    ) -> None:
        """Initialize the indexer and its input/output paths.

        Args:
            project_root (Path): Root directory of the project being indexed.
            corpus_docs_root (Path): dir containing documentation source files.
            corpus_code_root (Path): Directory containing source-code files.
            chunks_file (Path): Path where generated chunks will be saved.
            index_file (Path): Path where the BM25 index will be saved.
            mode (IndexingMode, optional): (LEXICAL, SEMANTIC, or HYBRID).
            max_chunk_size (int, optional): Maximum size chunk.
        """
        self.project_root = project_root
        self.corpus_docs_root = corpus_docs_root
        self.corpus_code_root = corpus_code_root
        self.chunks_file = chunks_file
        self.index_file = index_file
        self.vector_index_file = vector_index_file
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

    def build(self) -> int:
        """Chunk the corpus, build BM25, and save the persisted index."""
        Chunking(
            project_root=self.project_root,
            corpus_docs_root=self.corpus_docs_root,
            corpus_code_root=self.corpus_code_root,
            output_path=self.chunks_file,
            max_chunk_size=self.max_chunk_size,
        ).run()

        chunks = self._load_chunks()
        if self.mode == IndexingMode.LEXICAL:
            self._build_bm25(chunks)
        elif self.mode == IndexingMode.SEMANTIC:
            self._build_vector_index(chunks)
            print(
                "SEMANTIC Ingestion completed. "
                f"Indexed {len(chunks)} chunks under "
                f"'{self.vector_index_file}'."
            )
        elif self.mode == IndexingMode.HYBRID:
            self._build_bm25(chunks)
            self._build_vector_index(chunks)
            print(
                "HYBRID Ingestion completed. "
                f"Indexed {len(chunks)} chunks under "
                f"'{self.index_file}' and '{self.vector_index_file}'."
            )
        else:
            raise ValueError(f"Unsupported indexing mode: {self.mode}")

        return len(chunks)
