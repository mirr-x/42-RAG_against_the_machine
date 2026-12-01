""" Vector database implementation using LanceDB """

import lancedb

db = lancedb.connect("data/vector_db")

print(db)