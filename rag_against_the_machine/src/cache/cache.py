""" Cache for storing and retrieving data. """

from hashlib import sha256
from pathlib import Path
import sqlite3
import json


class SqlCache:
    def __init__(self, db_path: Path | str = "data/cache.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self):
        """Initialize the SQLite database and create the cache table if it doesn't exist."""
        self.conn = sqlite3.connect(self.db_path)
        cursor = self.conn.cursor()
        try:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    payload TEXT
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



    # def set(self, key, value):
    #     """Store a value in the cache."""
    #     self.cache[key] = value

    def get(self, key):
        """Retrieve a value from the cache."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                "SELECT payload FROM cache WHERE key = ?",
                (key)
            )
            return cursor.fetchone()
        finally:
            cursor.close()

    # def delete(self, key):
    #     """Remove a value from the cache."""
    #     if key in self.cache:
    #         del self.cache[key]

    # def clear(self):
    #     """Clear the entire cache."""
    #     self.cache.clear()

