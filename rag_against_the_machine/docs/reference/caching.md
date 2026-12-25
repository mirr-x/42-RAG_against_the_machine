# Retrieval Caching

The current cache is `src/cache/cache.py::SqlCache`. It stores serialized
`Chunk` objects in SQLite at `data/cache/cache.sqlite3` by default.

## Cache key

The cache key includes:

- retrieval mode
- BM25/vector index fingerprints
- query text
- result count
- optional chunk type

The key changes when index files or metadata change.

## Retrieval behavior

1. `Retriever.query()` creates the key.
2. `SqlCache.get()` is queried.
3. A hit is converted to `MinimalSource` or `Chunk` as requested.
4. A miss runs ranking and stores the resulting `Chunk` objects.

Clear the cache while no process is using it:

```bash
rm data/cache/cache.sqlite3
```

The database is generated state and is recreated on the next query.
