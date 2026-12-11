""" Vector database implementation using LanceDB """

from typing import List, Dict, Any
import lancedb


class VectorDatabase:
    def __init__(self, db_path: str = "data/processed/vector_db"):
        self.db = lancedb.connect(db_path)

    def count_records(self, table_name: str) -> int:
        """Return the number of records in a vector table."""
        table = self.db.open_table(table_name)
        return table.count_rows()

    def create_table(
        self,
        table_name: str,
        records: list,
        mode: str = "create",
    ) -> None:
        """
        Create a table in the vector database.

        Args:
            table_name (str): Name of the table to create.
            records (list): List of records to insert into the table.
            mode (str): Creation mode: "create", "exist_ok", or "overwrite".
        """
        if not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if not records:
            raise ValueError("Cannot create a table without records.")

        try:
            self.db.create_table(table_name, data=records, mode=mode)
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
        try:
            table.add(records)
        except ValueError as error:
            raise ValueError(
                f"Failed to add records to table '{table_name}': {error}"
            ) from error

    def delete_records(
        self,
        table_name: str,
        file_paths: set[str],
    ) -> None:
        """Delete records belonging to the given source files."""
        if not table_name.strip():
            raise ValueError("Table name cannot be empty.")
        if not file_paths:
            return

        table = self.db.open_table(table_name)
        try:
            for file_path in sorted(file_paths):
                escaped_path = file_path.replace("'", "''")
                table.delete(f"file_path = '{escaped_path}'")
        except ValueError as error:
            raise ValueError(
                f"Failed to delete records from table '{table_name}': "
                f"{error}"
            ) from error

    def search(
        self,
        table_name: str,
        query_vector: List[float],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search a table for records nearest to the query vector.

        Args:
            table_name: Name of the vector table to search.
            query_vector: Embedding vector used to find similar records.
            top_k: Maximum number of nearest records to return. Defaults to 5.

        Returns:
            The matching records ranked by vector similarity.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if not query_vector:
            raise ValueError("Query vector cannot be empty.")

        table = self.db.open_table(table_name)
        results = table.search(query=query_vector).limit(top_k).to_list()
        return results
