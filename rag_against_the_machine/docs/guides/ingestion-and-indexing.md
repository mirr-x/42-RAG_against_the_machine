# Ingestion and Indexing

The indexing pipeline prepares a source corpus, creates character-preserving
chunks, and builds the indexes selected by the current mode.

## Preparation

`make prepare-corpus` extracts `data/downloads/vllm-0.10.1.zip` and arranges
the source corpus under `data/raw/vllm-0.10.1/`. The code and documentation
roots are `data/raw/vllm-0.10.1/vllm` and `data/raw/vllm-0.10.1/docs`.

Use `make prepare-datasets` to extract public answered and unanswered datasets
before search or evaluation.

## Incremental manifest

The indexer maintains `data/processed/index_manifest.json`. It hashes source
files and decides whether each file needs to be rechunked or reused. Persisted
chunks are stored in `data/processed/chunks.jsonl`.

Generated data is excluded from version control.

## Building an index

```bash
make index MODE=lexical
make index MODE=semantic
make index MODE=hybrid
```

The default maximum chunk size is 2,000 characters:

```bash
make index MODE=lexical MAX_CHUNK_SIZE=2000
```

Lexical mode writes `data/processed/bm25.pkl`. Semantic and hybrid modes build
or reuse the LanceDB vector index under `data/processed/vector_db`.

## Related pages

- [Chunking](chunking.md)
- [Retrieval](retrieval.md)
- [Data formats](../reference/data-formats.md)
