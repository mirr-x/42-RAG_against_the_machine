"""Evaluation function skeletons."""

from pathlib import Path
import json

from pydantic import ValidationError

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05


def _load_and_validate_inputs(
    student_search_results_path: Path,
    dataset_path: Path,
) -> tuple[StudentSearchResults, RagDataset]:
    """Load and validate student results and reference dataset files."""

    if not student_search_results_path.exists():
        raise FileNotFoundError(
            "Student search results file not found: "
            f"{student_search_results_path}"
        )
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    try:
        with student_search_results_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            student_search_results_data = (
                StudentSearchResults.model_validate(json.load(f))
            )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValidationError,
    ) as exc:
        raise ValueError(
            "Unable to load or validate student search results file: "
            f"{student_search_results_path}: {exc}"
        ) from exc

    try:
        with dataset_path.open("r", encoding="utf-8") as f:
            dataset_data = RagDataset.model_validate(json.load(f))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValidationError,
    ) as exc:
        raise ValueError(
            f"Unable to load or validate dataset file: {dataset_path}: {exc}"
        ) from exc
    return student_search_results_data, dataset_data


def is_matching_source(
    retrieved: MinimalSource,
    expected: MinimalSource,
) -> bool:
    """Determine whether a retrieved source matches the expected source."""

    if retrieved.file_path != expected.file_path:
        return False

    if (
        retrieved.first_character_index < 0
        or retrieved.last_character_index < retrieved.first_character_index
        or expected.first_character_index < 0
        or expected.last_character_index < expected.first_character_index
    ):
        raise ValueError(
            "Source character ranges must be non-negative and valid."
        )

    x = max(retrieved.first_character_index, expected.first_character_index)
    y = min(retrieved.last_character_index, expected.last_character_index)
    intersection = max(0, y - x)

    x = max(retrieved.last_character_index, expected.last_character_index)
    y = min(retrieved.first_character_index, expected.first_character_index)
    union = max(0, x - y)

    if union <= 0:
        return False

    return intersection / union >= IOU_THRESHOLD


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> float:
    """Evaluate search results against a reference dataset."""

    _student_search_results_path = Path(student_search_results_path)
    _dataset_path = Path(dataset_path)

    student_search_results_data, dataset_data = _load_and_validate_inputs(
        _student_search_results_path,
        _dataset_path
    )

    answered_questions: dict[str, AnsweredQuestion] = {
        question.question_id: question
        for question in dataset_data.rag_questions
        if isinstance(question, AnsweredQuestion)
    }

    k = student_search_results_data.k
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    matched_questions: list[tuple[MinimalSearchResults, AnsweredQuestion]] = []
    for student_answer in student_search_results_data.search_results:
        correct_answer = answered_questions.get(student_answer.question_id)
        if correct_answer is not None and correct_answer.sources:
            matched_questions.append((student_answer, correct_answer))

    if not matched_questions:
        raise ValueError("No questions could be evaluated.")

    total_recall = 0.0
    for student_answer, correct_answer in matched_questions:
        retrieved_sources = student_answer.retrieved_sources[:k]

        matched_sources = 0
        for expected in correct_answer.sources:
            if any(
                is_matching_source(retrieved, expected)
                for retrieved in retrieved_sources
            ):
                matched_sources += 1
        total_recall += matched_sources / len(correct_answer.sources)

    average_recall = total_recall / len(matched_questions)
    print(
        f"Questions evaluated: {len(matched_questions)}"
    )
    print(
        f"Recall@{k}: "
        f"{average_recall:.2%}"
    )
    return average_recall
