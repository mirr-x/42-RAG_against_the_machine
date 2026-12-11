"""Tests for vector-store record updates."""

from pathlib import Path

from src.vectorstore.db import VectorDatabase


def test_delete_records_removes_only_selected_files(tmp_path: Path) -> None:
    vector_db = VectorDatabase(db_path=str(tmp_path / "vector_db"))
    vector_db.create_table(
        table_name="chunks",
        records=[
            {
                "id": "changed",
                "file_path": "vllm/changed.py",
                "vector": [1.0],
            },
            {
                "id": "deleted",
                "file_path": "vllm/deleted.py",
                "vector": [2.0],
            },
            {
                "id": "unchanged",
                "file_path": "vllm/unchanged.py",
                "vector": [3.0],
            },
            {
                "id": "quoted",
                "file_path": "vllm/user's_file.py",
                "vector": [4.0],
            },
        ],
    )

    vector_db.delete_records(
        "chunks",
        {"vllm/changed.py", "vllm/deleted.py"},
    )

    records = vector_db.search(
        table_name="chunks",
        query_vector=[1.0],
        top_k=4,
    )
    assert {record["id"] for record in records} == {
        "unchanged",
        "quoted",
    }
