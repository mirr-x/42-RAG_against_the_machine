""" Vector database implementation using LanceDB """

import lancedb

from src.embeddings.embedder import Embedder

class VectorDatabase:
    def __init__(self, db_path: str = "data/processed/vector_db"):
        self.db = lancedb.connect(db_path)


# table = db.create_table(
#     "test_chunks",
#     data=[sample_record],
#     mode="overwrite",
# )

if __name__ == "__main__":
    db = VectorDatabase().db
    embedder = Embedder()
    sample_text = "Python function that calculates a total price"

    sample_record = {
        "id": "test-1",
        "vector": embedder.embed(sample_text),
        "content": sample_text,
        "file_path": "test.py",
        "chunk_type": "code",
        "first_character_index": 0,
        "last_character_index": len(sample_text),
    }
    table = db.create_table("test_chunks", data=[sample_record], mode="overwrite")

    print("Sample record inserted into the vector database.")
    print("Sample record:", table.count_rows())