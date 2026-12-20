""" Cache for storing and retrieving data. """

from hashlib import sha256
from pathlib import Path
import sqlite3
import json

from src.models import Chunk
from src.config import CACHE_DB_FILE

TABLE_NAME = 'cache'
KEY_COLUMN = 'key'
DATA_COLUMN = 'data'


class SqlCache:
    def __init__(self, db_path: Path | str = CACHE_DB_FILE) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn: sqlite3.Connection
        self._init_db()

    def _init_db(self) -> None:
        """Initialize the SQLite database and cache table."""
        self.conn = sqlite3.connect(self.db_path)
        cursor = self.conn.cursor()
        try:
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    {KEY_COLUMN} TEXT PRIMARY KEY,
                    {DATA_COLUMN} TEXT
                )
            """)
            self.conn.commit()
        finally:
            cursor.close()

    @staticmethod
    def _create_key_fingerprint(
        query: str,
        k: int,
        mode: str,
        chunk_type: str | None,
        paths: tuple[Path | None, ...],
    ) -> str:
        """Create a unique key for the cache based on the query and paths.
        Args:
            query (str): The query string.
            k (int): The number of results to return.
            mode (str): The mode of the query.
            chunk_type (str | None): The type of the chunk.
            paths (tuple[Path | None, ...]): A tuple of Path objects or None.
        Returns:
            str: A hash string representing the unique key for the cache.
        """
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
                state.append(
                    {
                        "path": str(file.resolve()),
                        "last_changed": stat.st_mtime_ns,
                        "metadata_change_time": stat.st_ctime_ns,
                        "size": stat.st_size,
                    }
                )
        state.append({
            "mode": mode,
            "query": query,
            "k": k,
            "chunk_type": chunk_type,
        })
        state_json = json.dumps(state, separators=(",", ":"), sort_keys=True)
        return sha256(state_json.encode('utf-8')).hexdigest()

    def insert(self, key: str, value: list[Chunk]) -> None:
        """Store a value in the cache."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                f"""
                INSERT INTO {TABLE_NAME} ({KEY_COLUMN}, {DATA_COLUMN})
                VALUES (?, ?)
                ON CONFLICT({KEY_COLUMN})
                DO UPDATE SET {DATA_COLUMN} = excluded.{DATA_COLUMN}
                """,
                (
                    key,
                    json.dumps([
                        chunk.model_dump(mode="json") for chunk in value
                    ]),
                )
            )
            self.conn.commit()
        finally:
            cursor.close()

    def get(self, key: str) -> list[Chunk] | None:
        """Retrieve a value from the cache."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                f"SELECT {DATA_COLUMN} FROM {TABLE_NAME} "
                f"WHERE {KEY_COLUMN} = ?",
                (key,),
            )
            result = cursor.fetchone()
            if result is None:
                return None
            data = json.loads(result[0])
            return [Chunk.model_validate(chunk) for chunk in data]
        finally:
            cursor.close()

    def update(self, key: str, data: list[Chunk]) -> None:
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                f"UPDATE {TABLE_NAME} SET {DATA_COLUMN} = ? "
                f"WHERE {KEY_COLUMN} = ?",
                (
                    json.dumps([
                        chunk.model_dump(mode="json") for chunk in data
                    ]),
                    key,
                )
            )
            self.conn.commit()
        finally:
            cursor.close()

    def delete(self, key: str) -> None:
        """Remove a value from the cache."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                f"DELETE FROM {TABLE_NAME} WHERE {KEY_COLUMN} = ?",
                (key,)
            )
            self.conn.commit()
        finally:
            cursor.close()

    def clear(self) -> None:
        """Clear the entire cache."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(f"DELETE FROM {TABLE_NAME}")
            self.conn.commit()
        finally:
            cursor.close()

    def close(self) -> None:
        """Close the SQLite connection."""
        self.conn.close()

    def __enter__(self) -> "SqlCache":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
