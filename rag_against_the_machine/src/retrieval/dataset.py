"""Batch retrieval and JSON output methods."""

import json
from pathlib import Path
from typing import Literal

from pydantic import ValidationError
from tqdm import tqdm

from src.models import (
    Chunk,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    RagMode,
)


class DatasetMixin:
    """Process question datasets using the Retriever query interface."""

    def query(
        self,
        query: str,
        k: int,
        data_type: type[MinimalSource] | type[Chunk],
        chunk_type: Literal["code", "markdown"] | None,
    ) -> list[MinimalSource]:
        """Retrieve query results; implemented by Retriever."""
        raise NotImplementedError

    def query_batch(
        self,
        dataset_path: Path,
        save_directory: Path,
        k: int = 5,
        chunk_type: Literal["code", "markdown"] | None = None,
    ) -> Path:
        """Retrieve the top-k results for each question in a dataset."""
        if not dataset_path.exists():
            raise FileNotFoundError("Dataset file not found.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        try:
            save_directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ValueError(
                f"Error creating saved directory: {error}"
            ) from error

        try:
            with dataset_path.open("r", encoding="utf-8") as file:
                rag_dataset = RagDataset.model_validate(json.load(file))
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValidationError,
        ) as error:
            raise ValueError(
                f"Error loading or validating dataset file: {error}"
            ) from error

        effective_chunk_type = chunk_type
        mode = getattr(self, "mode", None)
        if (
            effective_chunk_type is None
            and mode not in (RagMode.SEMANTIC, RagMode.HYBRID)
        ):
            dataset_name = dataset_path.name.lower()
            if "docs" in dataset_name:
                effective_chunk_type = "markdown"
            elif "code" in dataset_name:
                effective_chunk_type = "code"

        results: list[MinimalSearchResults] = []
        for question in tqdm(
            rag_dataset.rag_questions,
            desc="Retrieving dataset questions",
            unit=" question",
        ):
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self.query(
                    question.question,
                    k,
                    MinimalSource,
                    effective_chunk_type,
                ),
            ))
        try:
            search_result = StudentSearchResults(search_results=results, k=k)
            result_path = save_directory / dataset_path.name
            with result_path.open("w", encoding="utf-8") as file:
                json.dump(search_result.model_dump(), file, indent=4)
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(
                f"Error saving search results: {error}"
            ) from error
        return result_path
