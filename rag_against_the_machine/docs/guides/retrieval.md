# Retrieval

Retrieval is implemented by `Retriever` and supports lexical, semantic, and
hybrid modes.

## Lexical retrieval

Lexical mode searches persisted BM25 indexes. Separate indexes can restrict
results to code or Markdown chunks. With no chunk type selected, the combined
BM25 corpus is searched.

The tokenizer normalizes identifier text and handles underscores and CamelCase
splitting for code queries.

## Semantic retrieval

Semantic mode embeds queries with `all-MiniLM-L6-v2` and searches a LanceDB
vector index. Semantic mode performs a global vector search and does not
support `chunk_type` filtering.

## Hybrid retrieval

Hybrid mode combines BM25 lexical ranking, semantic vector ranking, and
reciprocal-rank fusion.

## Cache behavior

After validation, `Retriever` checks `SqlCache` using a key containing the
mode, index fingerprint, query, `k`, and optional chunk type. Cache misses run
the normal ranking path and cache the resulting `Chunk` objects.

See [caching](../reference/caching.md) for the current implementation.
