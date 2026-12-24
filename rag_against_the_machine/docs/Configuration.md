# Configuration

## Corpus and Output Paths

Default paths are defined in `src/config.py`:

| Setting | Default |
|---|---|
| Corpus code root | `data/raw/vllm-0.10.1/vllm` |
| Corpus documentation root | `data/raw/vllm-0.10.1/docs` |
| Chunk file | `data/processed/chunks.jsonl` |
| BM25 index | `data/processed/bm25.pkl` |
| Vector index | `data/processed/vector_db` |
| Incremental manifest | `data/processed/index_manifest.json` |
| Cache database | `data/cache/cache.sqlite3` |

## Indexing

```bash
uv run python -m src index \
  --max_chunk_size 2000 \
  --mode lexical
```

- `max_chunk_size`: maximum character width for generated chunks.
- `mode`: `lexical`, `semantic`, or `hybrid`.

The incremental manifest records corpus file hashes, retrieval mode, and chunk
size. Changes can trigger partial or full index rebuilding.

## Retrieval

```bash
uv run python -m src search \
  --query "How does the OpenAI server work?" \
  --k 5 \
  --mode lexical
```

- `query`: search text.
- `k`: number of sources to retrieve.
- `mode`: retrieval mode.
- `chunk_type`: optional `code` or `markdown` filter for lexical retrieval.

## Datasets

Dataset input and output paths are CLI arguments. Standard locations are:

```text
data/datasets/AnsweredQuestions/
data/datasets/UnansweredQuestions/
data/output/search_results/UnansweredQuestions/
data/output/search_results_and_answer/UnansweredQuestions/
```

## Answer Generation

The answer generator uses `Qwen/Qwen3-0.6B` through Hugging Face Transformers.
It runs once-loaded model state per process or batch and limits evidence context
to the configured model token budget.
