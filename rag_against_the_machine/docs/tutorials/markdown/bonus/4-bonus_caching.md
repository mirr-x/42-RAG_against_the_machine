# Bonus 4: Add Caching to Retrieval

!!! warning "Historical implementation walkthrough"
    This tutorial describes the original bonus implementation and may use
    paths or module names that have since changed. The current cache
    implementation is `src/cache/cache.py::SqlCache`, as documented in
    [Retrieval Caching](../../../reference/caching.md).

> [Open the interactive HTML version](https://docs-xi-sooty-39.vercel.app/bonus-4-caching)

This tutorial rebuilds only the Bonus 4 caching changes previously added to this project. It follows the real change order: cache the loaded BM25 index, add persistent query-result storage, connect it to `Retriever`, then test the cache.

The original retrieval code is in `src/retrieval/retrieval.py`; its tests are in `tests/test_retrieval.py`. The new module is `src/retrieval/cache.py`. No indexing, ranking, model, or CLI redesign is part of this tutorial.

## What You Will Build

Two caches solve two different delays:

- An in-memory LRU cache avoids opening and unpickling the same BM25 index repeatedly in one Python process.
- A small SQLite database stores completed query results so later CLI processes can reuse them.

Both caches are optimizations. If the persistent query cache cannot be read or written, retrieval should still work normally.

Before coding, make sure the existing project tests pass. That gives you a baseline to compare against:

```bash
uv run pytest -q
```

## Step 1: Reuse the Loaded BM25 Index

### Problem

Before Bonus 4, every lexical or hybrid `Retriever` loaded the pickle file in `_load_index()`:

```python
with self.bm25_index_file.open("rb") as bm25_index_file:
    persisted_index = pickle.load(bm25_index_file)
```

Creating several retrievers in one process therefore repeated file reading and unpickling, even when the index had not changed.

### Concept

`functools.lru_cache` remembers a function's result for a set of arguments. The arguments must be hashable. `maxsize=8` retains up to eight loaded-index results; older, less recently used entries are evicted first. This cache is only in memory and disappears when the process exits.

A cached function must receive something that changes when the file is replaced. Otherwise, a call for an old index could return an earlier result.

### Small example

```python
from functools import lru_cache

@lru_cache(maxsize=2)
def square(number: int) -> int:
    print("calculating")
    return number * number

square(4)  # calculates
square(4)  # returns the remembered value
```

### Implementation

1. In `src/retrieval/retrieval.py`, import `lru_cache` from `functools`.
2. Add a module-level cached loader near the imports. Its two arguments are the resolved path and a file signature:

```python
@lru_cache(maxsize=8)
def _load_persisted_index(
    index_path: str,
    file_signature: tuple[int, int, int],
) -> Any:
    ...
```

3. In the function body, open `Path(index_path)` in binary-read mode and return `pickle.load(...)`. The signature is deliberately present for cache identity, even though the body does not need it; the previous implementation discarded its local value with `del file_signature`.
4. In `Retriever._load_index()`, replace the direct `open()` and `pickle.load()` call. First call `stat()` on `self.bm25_index_file`, then pass the resolved path and this tuple to `_load_persisted_index()`:

```python
(
    index_stat.st_mtime_ns,
    index_stat.st_ctime_ns,
    index_stat.st_size,
)
```

`st_mtime_ns` is modification time in nanoseconds. On Linux, `st_ctime_ns` is the metadata-change time, not the creation time. `st_size` is file size in bytes. Together they are the file signature used by this implementation.

Keep the existing checks immediately after the load. They validate the persisted dictionary, BM25 objects, and chunk lists; the LRU cache does not replace index validation.

### Exercise

Add the loader and update `_load_index()`. Explain to yourself why the signature must be part of the call arguments, even though `_load_persisted_index()` does not use it to open the file.

### Verification

Run the test added later, `test_loaded_bm25_index_is_reused_between_retrievers`. It creates two retrievers for one unchanged file and checks that `pickle.load()` is called once. Before that test exists, at least run the existing retrieval tests:

```bash
uv run pytest tests/test_retrieval.py -q
```

## Step 2: Fingerprint the Indexes

### Problem

The SQLite cache must not return results from an old index after the BM25 or vector index is rebuilt. The query key therefore needs to describe which index state produced a result.

### Concept

A fingerprint is a compact identifier for some state. This implementation gathers file metadata, serializes it consistently as JSON, then hashes that JSON with SHA-256. It fingerprints metadata, not every byte in the index.

For a vector index directory, one directory timestamp is not enough: changes happen to files inside the directory. The implementation therefore visits its files recursively and sorts them so the same set of files produces the same ordering.

### Small example

```python
import hashlib
import json

state = ["index.pkl", 123456, 4000]
encoded = json.dumps(state, separators=(",", ":"))
fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
```

### Implementation

1. Create `src/retrieval/cache.py`.
2. Add imports for `hashlib`, `json`, `Path`, and the other cache dependencies introduced in Step 3.
3. Add `index_fingerprint(paths: tuple[Path | None, ...]) -> str`.
4. For each path:
   - Skip `None`.
   - Use the path itself if it is a file.
   - If it is a directory, recursively collect files and sort them.
   - If it is missing, add a sentinel state with its path and `-1` metadata values.
   - For each existing candidate, record its resolved path, `st_mtime_ns`, `st_ctime_ns`, and `st_size`. If a file disappears while being inspected, skip it after catching `OSError`.
5. Encode the ordered state list as compact JSON and return its SHA-256 hex digest.

The precise state record in the implementation is a four-item tuple: path, modification time, change time, and size. Keep the order fixed because that order becomes part of the fingerprint.

### Exercise

Write the function for a single index file first. Then extend it to accept a directory and an optional `None` path. Think about why sorting recursive file paths matters.

### Verification

A simple check is to fingerprint an index twice without changing it and confirm the values match. Rewrite the index with a different size or metadata and confirm the fingerprint changes. The integration test in Step 5 verifies invalidation through actual queries.

## Step 3: Store Query Results in SQLite

### Problem

The LRU cache is lost when the command exits. Re-running the same search in a new CLI process still repeats retrieval. SQLite provides a small persistent store without adding a third-party dependency.

### Concept

A SQLite table maps a unique key to a value. Here, `cache_key` is the primary key and `payload` is JSON. A cache entry is data, not a Python object, so it must be serialized when saved and validated when read back.

The project's `Chunk` Pydantic model provides those conversion methods:

- `chunk.model_dump(mode="json")` creates JSON-compatible data.
- `Chunk.model_validate(data)` checks data and creates a `Chunk` again.

Use a parameterized SQL query (`WHERE cache_key = ?`) rather than inserting the key into SQL text. Parameter binding keeps values separate from SQL syntax.

### Small example

```python
payload = json.dumps([chunk.model_dump(mode="json") for chunk in chunks])
records = json.loads(payload)
restored = [Chunk.model_validate(record) for record in records]
```

### Implementation

In `src/retrieval/cache.py`, add `QueryCache` with these exact responsibilities:

1. **Initialization:** Save the cache path and set `enabled = False`. Create the parent directory and a table named `query_results` with:

```sql
cache_key TEXT PRIMARY KEY,
payload TEXT NOT NULL,
updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
```

Set `enabled = True` only after table creation succeeds. Catch `OSError` and `sqlite3.Error`; caching should be optional, not a reason to fail a search.
2. **Connections:** Add `_connect()` returning `closing(sqlite3.connect(cache_file, timeout=1))`. `closing()` ensures the connection closes when the `with` block ends. Use a one-second timeout so a locked cache does not wait indefinitely.
3. **Lookup:** `get(cache_key)` returns `None` when disabled or when no row exists. Otherwise, read `payload`, decode JSON, and validate every item as a `Chunk`. Treat SQLite, JSON, type, or validation errors as a cache miss. The earlier implementation deleted a corrupt row where possible, then returned `None`.
4. **Save:** `set(cache_key, chunks)` serializes each chunk with `model_dump(mode="json")` and `ensure_ascii=False`. In a database transaction, insert or replace the row and update its timestamp. Then trim the table to at most 10,000 rows, retaining rows ordered by latest save time and row ID. If saving fails, disable the cache for this instance; normal retrieval still returns its results.
5. **Corrupt-row cleanup:** Add a small `delete(cache_key)` method used by `get()` after invalid payloads. If cleanup itself fails, disable the cache.

The database table is deliberately simple. It stores only the key and serialized result; it does not store a separate query, mode, or index column because those are represented in the key.

### Exercise

Implement `__init__()` and `get()` first. Use a temporary database and verify a missing key returns `None`. Then implement `set()` and verify a saved chunk can be read back with its ID and metadata unchanged. Finally, add the row limit and graceful failure behavior.

### Verification

Use a temporary directory in a small test or REPL session. Save one `Chunk`, read it, and compare the restored model to the original. Also try a missing key. Cache failures should result in a miss or disabled cache, not an exception escaping into `Retriever.query()`.

## Step 4: Build a Query Key

### Problem

A query result is valid only for the same query settings and the same index state. A key based only on the text would accidentally mix modes, result counts, filters, or indexes.

### Concept

The query key is a deterministic hash of all inputs that can affect ranking. JSON gives a stable, structured representation; SHA-256 turns it into a compact string suitable for a database key.

The cache stores canonical `Chunk` results, not `MinimalSource` results. That lets both public return types reuse the same cached query. Conversion to `MinimalSource` still occurs after the cache lookup, using the existing `_chunks_to_minimal_sources()` method.

### Small example

```python
settings = ["lexical", "index-fingerprint", "alpha", 5, "code"]
encoded = json.dumps(settings, separators=(",", ":"))
key = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
```

Changing any item should produce a different key.

### Implementation

In `Retriever.__init__()`:

1. Call `index_fingerprint()` with `(self.bm25_index_file, self.vector_index_file)` and save the result as `self.cache_fingerprint`.
2. Put the SQLite file beside the BM25 index. The earlier naming rule was `<bm25-stem>.query_cache.sqlite3`; for `bm25.pkl`, that is `bm25.query_cache.sqlite3`.
3. Create `self.query_cache = QueryCache(cache_file)`.

Add `_query_cache_key(query, k, chunk_type)`. Serialize this ordered list as compact JSON, then return its SHA-256 hex digest:

1. `self.mode.value`
2. `self.cache_fingerprint`
3. `query`
4. `k`
5. `chunk_type`

The selected return class is intentionally omitted: cached values are always `Chunk` instances, and the caller-specific conversion happens later.

### Exercise

Implement `_query_cache_key()`. Call it twice with identical inputs and confirm it returns the same string. Change `k`, mode, or `chunk_type` and confirm the key changes.

### Verification

The query-cache hit and invalidation tests in Step 5 check the key indirectly. Include all five values in the same order in your implementation, and use compact JSON separators before hashing.

## Step 5: Connect the Cache to `Retriever.query()`

### Problem

The original `query()` validates the request, runs a mode-specific search, and then converts results to the requested type. The cache belongs between validation and conversion: invalid requests should never be cached, and cache entries should be shared by both return types.

### Concept

This is a cache-aside flow:

1. Look for a cached value.
2. If present, use it.
3. If missing, run the normal operation and save its result.

The existing search functions remain the source of truth. They still handle lexical, semantic, and hybrid ranking on a miss.

### Small example

```python
results = cache.get(key)
if results is None:
    results = run_search()
    cache.set(key, results)
```

### Implementation

1. Leave `_validate_query_request()` and `_validate_query_options()` at the beginning of `query()`.
2. Generate the key and call `self.query_cache.get(key)`.
3. If the result is `None`, run the existing lexical, semantic, or hybrid branch exactly as before. Add an unsupported-mode `ValueError` branch so `results` is always assigned.
4. Save newly computed chunks with `self.query_cache.set(key, results)`.
5. Leave the final `if data_type is MinimalSource` conversion after the cache block. Otherwise the cache could store one output shape and fail when another caller asks for `Chunk`.

### Exercise

Refactor only the body after the two validation calls. First make an uncached query work exactly as before. Then put `get()` before the mode branches and `set()` only in the miss branch. Do not put query execution inside `QueryCache`; that class should only store and return data.

### Verification

Run existing retrieval tests first. Queries should return the same ranked sources on both a miss and a hit. Try one query as `MinimalSource` and another call with the same settings as `Chunk`; both should reuse the same canonical cached chunks and return the requested type.

## Step 6: Add Regression Tests

### Problem

A cache can appear to work while returning stale data or still doing the expensive work on every call. Tests must prove both the optimization and its invalidation behavior.

### Concept

`monkeypatch` temporarily replaces a function during a test. It is useful for proving that a code path was not called. `tmp_path` gives each test an isolated directory, including an isolated SQLite cache file.

### Small example

```python
def fail_if_called(*args, **kwargs):
    raise AssertionError("This should have been a cache hit")

monkeypatch.setattr(Retriever, "_lexical_search", fail_if_called)
```

### Implementation

The actual test changes were only in `tests/test_retrieval.py`:

1. Add `Any` and `BinaryIO` imports for the pickle spy's type annotation.
2. Change `_write_index(path)` to accept `first_file_path: str = "vllm/one.py"`, then use that argument for its first fixture chunk. This lets a test rewrite the index with a distinguishable result.
3. Add `test_query_cache_reuses_results_across_retrievers`: perform one query, replace `_lexical_search` with a function that fails, make the same query using a new `Retriever`, and assert the cached source is returned.
4. Add `test_loaded_bm25_index_is_reused_between_retrievers`: wrap `pickle.load`, construct two retrievers for the same unchanged index, and assert the wrapper was called once.
5. Add `test_query_cache_invalidates_when_index_changes`: query an index whose first file is `vllm/one.py`, rewrite it so that fixture points to `vllm/updated.py`, query again, and assert the second result uses the new path.

The three tests prove different things: persistent query caching, in-process BM25 caching, and query-cache invalidation. Do not combine them into one test; a failure should identify which behavior broke.

### Exercise

Write the BM25 reuse test first, then the query hit test, then invalidation. For the hit test, make the second query impossible to satisfy through `_lexical_search`. For invalidation, change the fixture index contents and verify the returned source changes.

### Verification

Run the focused tests:

```bash
uv run pytest tests/test_retrieval.py -q
```

Then run the full project suite:

```bash
uv run pytest -q
```

In the previous implementation run, the retrieval tests passed with 16 tests and the full project suite passed with 62 tests. Counts may differ if other tests have changed since then; focus on the assertions and the final exit code.

## Failure Handling and Limits

The cache is optional. Its intended failure behavior is:

- If SQLite setup fails, mark the cache disabled and let the normal search run.
- If a read fails or cached JSON cannot be validated, treat it as a miss. Attempt to remove that corrupt row, but do not make retrieval depend on cleanup succeeding.
- If a write fails, disable the cache for the current `QueryCache` instance and return the already-computed search results normally.
- If BM25 index loading fails, keep the existing `_load_index()` error handling. The LRU loader must not hide a missing or invalid index.

The signatures and fingerprints use filesystem metadata, not a full content hash. This is cheaper, but it is possible in principle for a replacement to preserve all recorded metadata. The tests use normal file rewrites, which change the signature.

## Completion Checklist

- [ ] Repeated retriever construction reuses the loaded BM25 object for an unchanged file.
- [ ] Repeating a query in a new retriever returns saved `Chunk` objects without running lexical search again.
- [ ] Replacing the index changes the fingerprint/key, so an old query result is not returned.
- [ ] Query validation, retrieval ranking, and `MinimalSource` conversion still run in their original order.
- [ ] Focused retrieval tests and the full suite pass.
