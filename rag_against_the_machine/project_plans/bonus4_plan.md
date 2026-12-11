# Bonus 4 plan: Index and Query Caching

## Goal

Add caching that improves repeated retrieval without changing search results,
answer output schemas, or index correctness.

The implementation must:

- Reuse loaded index state within one process.
- Persist retrieval results in a bounded SQLite cache.
- Invalidate cached data when the index changes.
- Support cache inspection and clearing through the CLI.
- Allow retrieval commands to bypass caching.
- Keep generated answers and embeddings uncached.

## Current project state

The project already provides:

- BM25, semantic, and hybrid retrieval in `src/retrieval/retrieval.py`.
- A mode-aware incremental manifest in `src/indexing/manifest.py`.
- Persisted BM25 data at `data/processed/bm25.pkl`.
- Persisted chunk data at `data/processed/chunks.jsonl`.
- Persisted vector data at `data/processed/vector_db/`.
- `search`, `search_dataset`, `answer`, and `answer_dataset` CLI commands.
- Pydantic models for retrieval and answer outputs.
- Tests for retrieval, indexing, and CLI behavior.

No cache implementation currently exists.

## Implementation phases

### Phase 1: Cache configuration

Update `src/config.py` with:

```text
QUERY_CACHE_FILE = ROOT / "data/processed/cache.sqlite3"
CACHE_SCHEMA_VERSION = 1
CACHE_MAX_ENTRIES = 1000
CACHE_TTL_SECONDS = 86400
```

Keep paths and policy values configurable in code. Do not add a third-party
cache package.

### Phase 2: Cache models

Add cache-specific Pydantic models in `src/models.py` or a dedicated cache
module:

- `CacheSettings`
- `CacheEntry`
- `CacheStatus`

Validate:

- Positive cache size.
- Positive TTL.
- Valid schema version.
- Non-empty cache keys.
- Valid serialized `MinimalSource` lists.

Do not mix cache models with public RAG output models.

### Phase 3: Persistent query cache

Add:

```text
src/cache/
├── __init__.py
├── cache.py
└── fingerprint.py
```

Implement the SQLite cache with:

- `get(key) -> list[MinimalSource] | None`
- `set(key, sources) -> None`
- `clear() -> None`
- `status() -> CacheStatus`
- `remove_expired() -> int`
- `enforce_size_limit() -> int`

Requirements:

- Use parameterized SQL.
- Use SQLite transactions.
- Close connections with a context manager.
- Recreate a corrupt database safely.
- Apply TTL expiration.
- Apply LRU eviction at the configured entry limit.
- Store only serialized source locations.
- Never store chunk text or generated answers.

### Phase 4: Index fingerprint

Build one deterministic fingerprint for the current retrieval state.

Include:

- Manifest contents.
- Retrieval mode.
- Maximum chunk size.
- Cache schema version.
- BM25 index digest when lexical or hybrid retrieval is used.
- Vector index state digest when semantic or hybrid retrieval is used.

The manifest is the primary invalidation source. A missing or invalid manifest
must prevent cached query reuse.

### Phase 5: Process-level index cache

Add a process-level cache for loaded retrieval state.

Cache keys must include:

- BM25 index path.
- Vector index path.
- Retrieval mode.
- Index fingerprint.
- Cache schema version.

Reuse:

- BM25 objects.
- Chunk lists.
- Typed chunk lists.
- Source-offset lookup dictionaries.
- Vector database state when appropriate.

Do not mutate cached chunk lists.

### Phase 6: Query-cache integration

Integrate caching into `Retriever.query()` without changing existing public
return types or output schemas.

The flow should be:

1. Validate the query, `k`, data type, and chunk type.
2. Compute the current index fingerprint.
3. Build the query-cache key.
4. Check the persistent cache.
5. On a hit, validate and return `MinimalSource` objects.
6. On a miss, run the existing lexical, semantic, or hybrid search.
7. Convert results to `MinimalSource` objects.
8. Store the sources in the cache.
9. Return the sources.

The cache applies only when `data_type is MinimalSource`. Answer generation
continues to retrieve `Chunk` objects and uses `resolve_sources()` where
needed.

Cache key inputs:

- Normalized query.
- `k`.
- Retrieval mode.
- Chunk type.
- Index fingerprint.
- Cache schema version.

Normalize queries by stripping outer whitespace, collapsing repeated
whitespace, and applying the same case normalization used by retrieval.

### Phase 7: CLI integration

Add:

```bash
uv run python -m src cache_status
uv run python -m src cache_clear
```

Add `--no_cache` to:

- `search`
- `search_dataset`
- `answer`
- `answer_dataset`

`cache_status` should report:

- Cache schema version.
- Entry count.
- Hit count.
- Miss count.
- Expired entries removed.
- Cache file path.
- Current index fingerprint.

`cache_clear` must remove query entries and reset statistics without deleting
the BM25 or vector indexes.

### Phase 8: Tests

Add `tests/test_cache.py` for:

- First-query miss and second-query hit.
- Query normalization.
- Different `k`, mode, and chunk type.
- TTL expiration.
- LRU eviction.
- Cache clear and statistics reset.
- Missing cache database creation.
- Corrupt cache database recovery.
- Index fingerprint invalidation.
- `--no_cache` bypass.

Extend `tests/test_retrieval.py` for:

- Repeated query calls.
- One index load per identical process configuration.
- Invalid index configuration not using stale state.
- Dataset query reuse.

Extend `tests/test_answer_command.py` for:

- `cache_status`.
- `cache_clear`.
- No-cache CLI behavior.

Cache tests must not download the Qwen model.

### Phase 9: Performance verification

Measure in the current environment:

- Single-query cold start.
- Repeated identical query.
- 100-document question dataset.
- 99-code-question dataset.
- Cache hit/miss percentages.
- Cache entry count and eviction behavior.

Verify:

- Retrieval results remain unchanged.
- Recall@5 remains at or above existing scores.
- Cached queries are substantially faster than uncached queries.
- Cache size remains within the configured limit.

Do not claim a speedup until it is measured.

### Phase 10: Documentation

Update `README.md` with:

- Cache architecture.
- Cache database location.
- Process-level and persistent cache scopes.
- Key and fingerprint design.
- TTL and LRU defaults.
- Automatic invalidation.
- `cache_status`, `cache_clear`, and `--no_cache` usage.
- Measured performance results.
- Explicit note that generated answers and embeddings are not cached.

### Phase 11: Final validation

Run:

```bash
uv run pytest -q
make lint
uv run python -m src cache_status
uv run python -m src cache_clear
uv run python -m src search --query "How does the OpenAI server work?" --k 5
uv run python -m src search --query "How does the OpenAI server work?" --k 5
uv run python -m src search --query "How does the OpenAI server work?" --k 5 --no_cache
```

Verify:

- First query is a miss.
- Second identical query is a hit.
- No-cache query does not alter cache statistics.
- Cache clearing removes entries.
- Search JSON remains valid.
- Recall and source ranges remain unchanged.
- Tests and lint pass.

## Completion criteria

- [ ] Process-level index cache is implemented.
- [ ] Persistent query cache is implemented under `data/processed/`.
- [ ] Cache keys include query, `k`, mode, chunk type, and index fingerprint.
- [ ] Cache entries invalidate automatically after index changes.
- [ ] TTL and LRU limits are enforced.
- [ ] Corrupt cache state recovers safely.
- [ ] `cache_status`, `cache_clear`, and `--no_cache` work.
- [ ] Dataset searches reuse individual query entries.
- [ ] Generated answers and embeddings remain uncached.
- [ ] Tests cover hits, misses, eviction, expiry, invalidation, and errors.
- [ ] Performance is measured in the current environment.
- [ ] Recall and output schemas remain unchanged.
- [ ] `make lint` passes.
- [ ] Full pytest suite passes.
- [ ] README documents the cache implementation and results.
