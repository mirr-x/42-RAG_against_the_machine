"""CLI for the RAG system"""

import json
import sys
import uuid
from pathlib import Path
from time import perf_counter
from typing import Literal

from src.config import (
    BM25_INDEX_FILE,
    CACHE_DB_FILE,
    CHUNKS_FILE,
    CORPUS_CODE_ROOT,
    CORPUS_DOCS_ROOT,
    INDEX_MANIFEST_FILE,
    ROOT,
    VECTOR_INDEX_FILE,
)
from src.evaluation.evaluation import evaluate as _evaluate
from src.generation.generation import Generation
from src.generation.llm import LLM
from src.indexing.indexing import Indexer
from src.models import (
    Chunk,
    MinimalSearchResults,
    MinimalSource,
    RagMode,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retrieval import Retriever


class CLI:
    """CLI for the RAG system"""

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Evaluate retrieval results against a reference dataset."""
        _evaluate(
            student_search_results_path=student_search_results_path,
            dataset_path=dataset_path,
        )

    def index(
        self,
        max_chunk_size: int = 2000,
        mode: str = "lexical",
    ) -> None:
        """Index the documentation and code corpus"""
        try:
            mode_enum = RagMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid RagMode: {mode}. "
                f"Valid modes are: {[m.value for m in RagMode]}"
            ) from exc

        Indexer(
            project_root=ROOT,
            corpus_docs_root=CORPUS_DOCS_ROOT,
            corpus_code_root=CORPUS_CODE_ROOT,
            chunks_file=CHUNKS_FILE,
            index_file=BM25_INDEX_FILE,
            vector_index_file=VECTOR_INDEX_FILE,
            manifest_file=INDEX_MANIFEST_FILE,
            mode=mode_enum,
            max_chunk_size=max_chunk_size,
        ).build()

    def search(self, query: str, k: int = 5, mode: str = "lexical") -> None:
        """Search the index and print a StudentSearchResults JSON object."""
        try:
            mode_enum = RagMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid RagMode: {mode}. "
                f"Valid modes are: {[m.value for m in RagMode]}"
            ) from exc

        retriever = Retriever(
            bm25_index_file=BM25_INDEX_FILE,
            vector_index_file=VECTOR_INDEX_FILE,
            mode=mode_enum,
            cache_file=CACHE_DB_FILE,
        )
        try:
            results: list[MinimalSource] = retriever.query(
                query, k, MinimalSource
            )
            output = StudentSearchResults(
                search_results=[
                    MinimalSearchResults(
                        question_id=str(uuid.uuid4()),
                        question=query,
                        retrieved_sources=results,
                    )
                ],
                k=k,
            )
            print(
                json.dumps(output.model_dump(), ensure_ascii=False, indent=4)
            )
        finally:
            retriever.close()

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 5,
        mode: str = "lexical",
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> None:
        """Answer questions from a dataset and save the results to a file"""
        dataset_path_obj: Path = Path(dataset_path)
        save_directory_obj: Path = Path(save_directory)
        try:
            mode_enum = RagMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid RagMode: {mode}. "
                f"Valid modes are: {[m.value for m in RagMode]}"
            ) from exc

        retriever = Retriever(
            bm25_index_file=BM25_INDEX_FILE,
            vector_index_file=VECTOR_INDEX_FILE,
            mode=mode_enum,
            cache_file=CACHE_DB_FILE,
        )
        try:
            print(
                "Saved student_search_results to ",
                retriever.query_batch(
                    dataset_path=dataset_path_obj,
                    save_directory=save_directory_obj,
                    k=k,
                    chunk_type=chunk_type,
                ),
            )
        finally:
            retriever.close()

    def answer(
        self,
        question: str,
        k: int = 5,
        context: Literal["code", "markdown"] | None = None,
        mode: str = "lexical",
    ) -> None:
        """Answer a question and print StudentSearchResultsAndAnswer JSON."""
        start_time = perf_counter()
        try:
            mode_enum = RagMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid RagMode: {mode}. "
                f"Valid modes are: {[m.value for m in RagMode]}"
            ) from exc

        retriever = Retriever(
            bm25_index_file=BM25_INDEX_FILE,
            vector_index_file=VECTOR_INDEX_FILE,
            mode=mode_enum,
            cache_file=CACHE_DB_FILE,
        )
        try:
            sources: list[Chunk] = retriever.query(
                query=question,
                k=k,
                data_type=Chunk,
                chunk_type=context,
            )
            qwen_llm = LLM(model_name="Qwen/Qwen3-0.6B")
            generation = Generation(llm=qwen_llm)
            answer = generation.generate(
                question=question,
                retrieved_sources=sources,
            )
            output = StudentSearchResultsAndAnswer(
                search_results=[answer],
                k=k,
            )
            print(
                json.dumps(output.model_dump(), ensure_ascii=False, indent=4)
            )
            print(
                f"Time: {perf_counter() - start_time:.2f} seconds",
                file=sys.stderr,
            )
        finally:
            retriever.close()

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        k: int | None = None,
        mode: str = "lexical",
    ) -> None:
        """Generate answers for student search results and save them."""
        start_time = perf_counter()
        dataset_path: Path = Path(student_search_results_path)
        save_directory_path: Path = Path(save_directory)

        try:
            mode_enum = RagMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid RagMode: {mode}. "
                f"Valid modes are: {[m.value for m in RagMode]}"
            ) from exc

        retriever = Retriever(
            bm25_index_file=BM25_INDEX_FILE,
            vector_index_file=VECTOR_INDEX_FILE,
            mode=mode_enum,
            cache_file=CACHE_DB_FILE,
        )
        try:
            qwen_llm = LLM(model_name="Qwen/Qwen3-0.6B")
            generation = Generation(llm=qwen_llm)
            print(
                "Saved student_search_results_and_answer to ",
                generation.generate_batch(
                    dataset_path=dataset_path,
                    save_directory=save_directory_path,
                    retriever=retriever,
                    k=k,
                ),
            )
        finally:
            close = getattr(retriever, "close", None)
            if close is not None:
                close()
        print(f"Time: {perf_counter() - start_time:.2f} seconds")
