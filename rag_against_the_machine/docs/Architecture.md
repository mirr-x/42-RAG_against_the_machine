# Architecture

## Pipeline

```mermaid
flowchart LR
  C[Python and Markdown corpus] --> P[Chunkers]
  P --> J[Persisted chunks]
  J --> I[Indexing and manifest]
  I --> B[BM25 indexes]
  I --> E[Sentence Transformer embeddings]
  E --> V[LanceDB vector index]
  Q[Question] --> R[Retriever]
  B --> R
  V --> R
  R --> M[SQLite query cache]
  R --> S[Ranked source ranges]
  S --> X[Resolve indexed chunks]
  X --> K[Trimmed evidence context]
  K --> L[Qwen3-0.6B]
  L --> A[Grounded answer]
  S --> EV[Recall at k or Moulinette]
```

## Source Modules

- `src/chunking/`: parses Python AST structures and Markdown headings into
  character-preserving chunks.
- `src/indexing/`: creates BM25 or vector indexes and maintains the incremental
  index manifest.
- `src/retrieval/`: loads persisted indexes and ranks lexical, semantic, or
  hybrid results.
- `src/generation/`: constructs grounded context and runs `Qwen/Qwen3-0.6B`.
- `src/evaluation/`: performs local Recall@k evaluation.
- `src/cache/`: provides persistent retrieval caching.
- `src/vectorstore/`: stores and searches semantic vector records.
- `src/api/`: exposes the project through a FastAPI application.
- `src/models.py`: defines Pydantic contracts for chunks, datasets, sources,
  search results, and answers.
- `src/cli/cli.py`: exposes the Python Fire command-line interface.

## Source Representation

Retrieved sources contain only a file path and character range:

```json
{
  "file_path": "data/raw/vllm-0.10.1/docs/usage/faq.md",
  "first_character_index": 0,
  "last_character_index": 1565
}
```

Chunk content remains internal to indexing and retrieval. Public search output
does not expose chunk text.

## Chunking

Python chunks preserve AST structure and original character offsets. Markdown
chunks preserve heading metadata and are split at safe boundaries. The maximum
chunk width is configurable and is enforced for both chunk types.

## Retrieval

Lexical retrieval uses BM25 and a shared tokenizer that handles underscores
and CamelCase identifiers consistently. Semantic retrieval uses embeddings and
the vector store. Hybrid retrieval combines lexical and semantic rankings.

## Answer Generation

Answer generation resolves retrieved source ranges back to indexed chunks,
labels the evidence, and sends a grounded prompt to Qwen. The model is loaded
once per process or batch rather than once per question.

## Evaluation

Local evaluation validates search output and the answered reference dataset,
then calculates source-level Recall@k. Moulinette remains the official external
grading mechanism.
