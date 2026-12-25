# Embeddings and Semantic Search

Semantic search uses Sentence Transformers and LanceDB.

## Embedding model

The project uses `sentence-transformers/all-MiniLM-L6-v2`. Query and chunk
embeddings are normalized for vector similarity search.

## Vector index

The vector index is persisted under `data/processed/vector_db`. It stores chunk
records and supports nearest-neighbor retrieval.

Build it with:

```bash
make index MODE=semantic
```

Hybrid mode builds or reuses both BM25 and vector indexes:

```bash
make index MODE=hybrid
```

## Chunk type filtering

Semantic mode does not support `chunk_type` filtering. Hybrid mode can filter
lexical candidates but combines semantic candidates from a global vector
search.
