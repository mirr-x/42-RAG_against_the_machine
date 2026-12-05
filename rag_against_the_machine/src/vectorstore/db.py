""" Vector database implementation using LanceDB """

import lancedb
from typing import List, Dict, Any


class VectorDatabase:
    def __init__(self, db_path: str = "data/processed/vector_db"):
        self.db = lancedb.connect(db_path)

    def create_table(
        self,
        table_name: str,
        data: list,
        mode: str = "create",
    ) -> None:
        """
        Create a table in the vector database.

        Args:
            table_name (str): Name of the table to create.
            data (list): List of records to insert into the table.
            mode (str): Creation mode: "create", "exist_ok", or "overwrite".
        """
        if not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if not data:
            raise ValueError("Cannot create a table without records.")

        try:
            self.db.create_table(table_name, data=data, mode=mode)
        except ValueError as error:
            raise ValueError(
                f"Failed to create table '{table_name}': {error}"
            ) from error

    def add_records(
        self,
        table_name: str,
        records: List[Dict[str, Any]]
    ) -> None:
        """
        Add records to an existing table in the vector database.

        Args:
            table_name (str): Name of the table to add records to.
            records (List[Dict[str, Any]]): List of records to add.
        """
        if not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if not records:
            raise ValueError("Cannot add empty records.")

        table = self.db.open_table(table_name)
        if table is None:
            raise ValueError(f"Table '{table_name}' does not exist.")
        try:
            table.add(records)
        except ValueError as error:
            raise ValueError(
                f"Failed to add records to table '{table_name}': {error}"
            ) from error

    def search(
        self,
        table_name: str,
        query_vector: List[float],
        top_k: int = 5
    ): # == add type hints
        """Search a table for records nearest to the query vector.

        Args:
            table_name: Name of the vector table to search.
            query_vector: Embedding vector used to find similar records.
            top_k: Maximum number of nearest records to return. Defaults to 5.

        Returns:
            The matching records ranked by vector similarity.
        """
        if not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if not query_vector:
            raise ValueError("Query vector cannot be empty.")

        table = self.db.open_table(table_name)
        if table is None:
            raise ValueError(f"Table '{table_name}' does not exist.")

        results = table.search(query=query_vector).limit(top_k).to_list()
        return results


from src.embeddings.embedder import Embedder

if __name__ == "__main__":
    embedder = Embedder()
    vector_db = VectorDatabase()

    texts = [
        "Load a machine learning model",
        "Configure an HTTP server",
        "Initialize neural network weights",
    ]

    vectors = embedder.embed(texts)

    records = [
        {
            "id": f"test-{i}",
            "vector": vectors[i],
            "content": text,
            "file_path": "test.py",
            "chunk_type": "code",
            "first_character_index": 0,
            "last_character_index": len(text),
        }
        for i, text in enumerate(texts)
    ]

    vector_db.create_table("test_chunks", records)

    query = "How do I initialize an AI model?"
    query_vector = embedder.embed(query)

    results = vector_db.search(
        "test_chunks",
        query_vector,
        top_k=2,
    )

    for result in results:
        print(result["content"], result["_distance"])
