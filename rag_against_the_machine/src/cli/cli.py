""" CLI for the RAG system """

import json
import sys
import uuid
from pathlib import Path
from time import perf_counter
from typing import List, Literal

from src.config import (
    CHUNKS_FILE,
    CORPUS_CODE_ROOT,
    CORPUS_DOCS_ROOT,
    BM25_INDEX_FILE,
    VECTOR_INDEX_FILE,
    ROOT,
)
from src.evaluation.evaluation import evaluate as _evaluate
from src.generation.generation import Generation
from src.retrieval.retrieval import Retriever
from src.indexing.indexing import Indexer
from src.models import (
    Chunk,
    IndexingMode,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
)
from src.generation.llm import LLM


class CLI:
    """ CLI for the RAG system """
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
        mode: str = "hybrid",
    ) -> None:
        """ Index the documentation and code corpus """
        try:
            mode_enum = IndexingMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid indexing mode: {mode}. "
                f"Valid modes are: {[m.value for m in IndexingMode]}"
            ) from exc
        Indexer(
            project_root=ROOT,
            corpus_docs_root=CORPUS_DOCS_ROOT,
            corpus_code_root=CORPUS_CODE_ROOT,
            chunks_file=CHUNKS_FILE,
            index_file=BM25_INDEX_FILE,
            vector_index_file=VECTOR_INDEX_FILE,
            mode=mode_enum,
            max_chunk_size=max_chunk_size
        ).build()

    def search(self, query: str, k: int = 5) -> None:
        """Search the index and print a StudentSearchResults JSON object."""
        retriever = Retriever(index_file=BM25_INDEX_FILE)
        results: List[MinimalSource] = retriever.query(
            query,
            k,
            MinimalSource
        )
        output = StudentSearchResults(
            search_results=[MinimalSearchResults(
                question_id=str(uuid.uuid4()),
                question=query,
                retrieved_sources=results,
            )],
            k=k,
        )
        print(json.dumps(output.model_dump(), ensure_ascii=False, indent=4))

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 5,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> None:
        """ Answer questions from a dataset and save the results to a file """
        dataset_path_obj: Path = Path(dataset_path)
        save_directory_obj: Path = Path(save_directory)

        print(
            'Saved student_search_results to ',
            Retriever(index_file=BM25_INDEX_FILE).query_batch(
                dataset_path=dataset_path_obj,
                save_directory=save_directory_obj,
                k=k,
                chunk_type=chunk_type,
            ))

    def answer(
        self,
        question: str,
        k: int = 5,
        context: Literal["code", "markdown"] | None = None
    ) -> None:
        """Answer a question and print a MinimalAnswer JSON object."""
        start_time = perf_counter()
        sources: List[Chunk] = Retriever(index_file=BM25_INDEX_FILE).query(
            question,
            k,
            Chunk,
            chunk_type=context
        )
        qwen_llm = LLM(model_name="Qwen/Qwen3-0.6B")
        generation = Generation(llm=qwen_llm)
        answer = generation.generate(
            question=question,
            retrieved_sources=sources
        )
        print(json.dumps(answer.model_dump(), ensure_ascii=False, indent=4))
        print(
            f"Time: {perf_counter() - start_time:.2f} seconds",
            file=sys.stderr,
        )

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        k: int | None = None,
    ) -> None:
        """Generate answers for student search results and save them."""
        start_time = perf_counter()
        dataset_path: Path = Path(student_search_results_path)
        save_directory_path: Path = Path(save_directory)

        retriever = Retriever(index_file=BM25_INDEX_FILE)
        qwen_llm = LLM(model_name="Qwen/Qwen3-0.6B")
        generation = Generation(llm=qwen_llm)
        print(
            'Saved student_search_results_and_answer to ',
            generation.generate_batch(
                dataset_path=dataset_path,
                save_directory=save_directory_path,
                retriever=retriever,
                k=k
            )
        )
        print(f"Time: {perf_counter() - start_time:.2f} seconds")
