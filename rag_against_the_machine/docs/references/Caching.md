# Retrieval Cache

The retriever stores completed query results in SQLite at
`data/cache/cache.sqlite3` by default. Cached values are full `Chunk` objects;
search results are converted to source-only responses after lookup.

The cache key includes the retrieval mode, index fingerprint, query, result
count, and optional chunk type. For semantic or hybrid searches, the vector
index contributes to the fingerprint. This keeps results for different search
settings separate and prevents reuse after the indexed files change.

The cache is used by the CLI and API through `Retriever.query()`. To clear it,
remove the SQLite database while the application is stopped:

```bash
rm data/cache/cache.sqlite3
```

The database is generated state and will be recreated on the next query.

See the [caching tutorial](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/4-bonus_caching)
for the project's caching walkthrough. That tutorial describes an earlier
implementation; use this page and the current `src/cache/cache.py` and
`src/retrieval/retriever.py` files as the reference for current behavior.
