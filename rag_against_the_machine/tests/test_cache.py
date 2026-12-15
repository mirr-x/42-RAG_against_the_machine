
from pathlib import Path
from src.cache.cache import Cache


def test_different_mode_produces_different_fingerprint():
    first = Cache._create_key_fingerprint(
        "python", 5, "bm25", None, ()
    )
    second = Cache._create_key_fingerprint(
        "python", 5, "semantic", None, ()
    )

    assert first != second


def test_different_chunk_type_produces_different_fingerprint():
    first = Cache._create_key_fingerprint(
        "python", 5, "bm25", "code", ()
    )
    second = Cache._create_key_fingerprint(
        "python", 5, "bm25", "markdown", ()
    )

    assert first != second

def test_file_change_produces_different_fingerprint(tmp_path):
    file = tmp_path / "index.pkl"
    file.write_text("old data")

    first = Cache._create_key_fingerprint(
        "python", 5, "bm25", None, (file,)
    )

    file.write_text("new data with more content")

    second = Cache._create_key_fingerprint(
        "python", 5, "bm25", None, (file,)
    )

    assert first != second


def test_adding_file_to_directory_changes_fingerprint(tmp_path):
    directory = tmp_path / "indexes"
    directory.mkdir()

    first_file = directory / "index.pkl"
    first_file.write_text("index data")

    first = Cache._create_key_fingerprint(
        "python", 5, "bm25", None, (directory,)
    )

    second_file = directory / "vector.db"
    second_file.write_text("vector data")

    second = Cache._create_key_fingerprint(
        "python", 5, "bm25", None, (directory,)
    )

    assert first != second

