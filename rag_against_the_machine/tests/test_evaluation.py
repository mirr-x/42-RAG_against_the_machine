"""Tests for retrieval evaluation."""

import json
from pathlib import Path

import pytest

from src.evaluation.evaluation import evaluate, is_matching_source
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def _source(path: str, start: int, end: int) -> MinimalSource:
    return MinimalSource(
        file_path=path,
        first_character_index=start,
        last_character_index=end,
    )


def test_is_matching_source_uses_file_and_iou_threshold() -> None:
    expected = _source("docs/guide.md", 0, 100)

    assert is_matching_source(_source("docs/guide.md", 95, 100), expected)
    assert not is_matching_source(
        _source("docs/guide.md", 96, 100),
        expected,
    )
    assert not is_matching_source(
        _source("docs/other.md", 0, 100),
        expected,
    )
    assert not is_matching_source(
        _source("docs/guide.md", 101, 110),
        expected,
    )


def test_is_matching_source_rejects_invalid_ranges() -> None:
    with pytest.raises(ValueError, match="character ranges"):
        is_matching_source(
            _source("docs/guide.md", 10, 5),
            _source("docs/guide.md", 0, 20),
        )


def test_evaluate_calculates_macro_recall_at_k(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    student_results = StudentSearchResults(
        k=1,
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="Question one",
                retrieved_sources=[
                    _source("docs/one.md", 0, 100),
                    _source("docs/two.md", 0, 100),
                ],
            ),
            MinimalSearchResults(
                question_id="q2",
                question="Question two",
                retrieved_sources=[_source("docs/wrong.md", 0, 100)],
            ),
        ],
    )
    reference = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="Question one",
                answer="Answer one",
                sources=[
                    _source("docs/one.md", 0, 100),
                    _source("docs/two.md", 0, 100),
                ],
            ),
            AnsweredQuestion(
                question_id="q2",
                question="Question two",
                answer="Answer two",
                sources=[_source("docs/right.md", 0, 100)],
            ),
        ],
    )
    results_path = tmp_path / "results.json"
    dataset_path = tmp_path / "dataset.json"
    results_path.write_text(
        student_results.model_dump_json(),
        encoding="utf-8",
    )
    dataset_path.write_text(reference.model_dump_json(), encoding="utf-8")

    score = evaluate(str(results_path), str(dataset_path))

    assert score == pytest.approx(0.25)
    assert capsys.readouterr().out == (
        "Questions evaluated: 2\n"
        "Recall@1: 25.00%\n"
    )


def test_evaluate_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Student search results"):
        evaluate(
            str(tmp_path / "missing-results.json"),
            str(tmp_path / "missing-dataset.json"),
        )


def test_evaluate_rejects_malformed_results_json(tmp_path: Path) -> None:
    results_path = tmp_path / "results.json"
    dataset_path = tmp_path / "dataset.json"
    results_path.write_text("{", encoding="utf-8")
    dataset_path.write_text(
        json.dumps({"rag_questions": []}),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unable to load or validate student search results",
    ):
        evaluate(str(results_path), str(dataset_path))
