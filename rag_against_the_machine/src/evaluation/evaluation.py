"""Evaluation function skeletons."""

from src.models import MinimalSource


def is_matching_source(
    retrieved: MinimalSource,
    expected: MinimalSource,
) -> bool:
    """Determine whether a retrieved source matches the expected source."""
    raise NotImplementedError


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> float:
    """Evaluate search results against a reference dataset."""
    raise NotImplementedError
