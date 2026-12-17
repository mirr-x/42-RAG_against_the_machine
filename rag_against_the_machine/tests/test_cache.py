
import sqlite3
from pathlib import Path

import pytest

from src.cache.cache import SqlCache
from src.config import CACHE_DB_FILE
from src.models import Chunk, CodeChunk


def test_different_mode_produces_different_fingerprint():
    first = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", None, ()
    )
    second = SqlCache._create_key_fingerprint(
        "python", 5, "semantic", None, ()
    )

    assert first != second


def test_different_chunk_type_produces_different_fingerprint():
    first = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", "code", ()
    )
    second = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", "markdown", ()
    )

    assert first != second

def test_file_change_produces_different_fingerprint(tmp_path):
    file = tmp_path / "index.pkl"
    file.write_text("old data")

    first = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", None, (file,)
    )

    file.write_text("new data with more content")

    second = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", None, (file,)
    )

    assert first != second


def test_adding_file_to_directory_changes_fingerprint(tmp_path):
    directory = tmp_path / "indexes"
    directory.mkdir()

    first_file = directory / "index.pkl"
    first_file.write_text("index data")

    first = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", None, (directory,)
    )

    second_file = directory / "vector.db"
    second_file.write_text("vector data")

    second = SqlCache._create_key_fingerprint(
        "python", 5, "bm25", None, (directory,)
    )

    assert first != second


# ── _init_db tests ──


def test_cache_defaults_to_configured_cache_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cache = SqlCache()
    try:
        assert cache.db_path == CACHE_DB_FILE
    finally:
        cache.close()


def test_init_db_creates_committed_schema_idempotently(tmp_path: Path) -> None:
    """_init_db creates the file, defines the schema, commits it, and is safe to re-run."""
    db_path = tmp_path / "cache.db"

    cache = SqlCache(db_path=db_path)
    try:
        assert db_path.exists()
        assert isinstance(cache.conn, sqlite3.Connection)
        
        # Verify idempotency (calling again does not raise or duplicate)
        cache._init_db()
    finally:
        cache.conn.close()

    # Open a fresh connection to verify the table and columns were committed
    with sqlite3.connect(db_path) as conn:
        columns = {
            row[1]: (row[2], row[5])  # {name: (type, is_primary_key)}
            for row in conn.execute("PRAGMA table_info(cache)").fetchall()
        }

    assert columns == {
        "key": ("TEXT", 1),
        "data": ("TEXT", 0),
    }


def test_insert_get_and_persistence_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.sqlite3"
    chunk = Chunk(
        id="one",
        content="alpha",
        file_path="vllm/one.py",
        chunk_type="code",
        first_character_index=0,
        last_character_index=5,
        metadata=CodeChunk(
            name="one",
            type="function",
            signature="def one():",
        ),
    )

    cache = SqlCache(db_path=db_path)
    try:
        cache.insert("query-key", [chunk])
        assert cache.get("query-key") == [chunk]
    finally:
        cache.close()

    with SqlCache(db_path=db_path) as reopened:
        assert reopened.get("query-key") == [chunk]
