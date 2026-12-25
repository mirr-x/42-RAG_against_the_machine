# RAG Against the Machine

A local retrieval-augmented generation system for Python and Markdown source
code.

<figure markdown="1" style="margin: 2rem 0;">
  ![Code a simple RAG from scratch](images/code_rag_from_swissjpg.jpg){ width="100%" loading="lazy" }
  <figcaption>RAG Against the Machine build a local retrieval-augmented generation pipeline from source to answer.</figcaption>
</figure>

## End-to-end flow

```mermaid
flowchart LR
  C[Python and Markdown corpus] --> P[Chunkers]
  P --> J[Persisted chunks]
  J --> I[Lexical, semantic, or hybrid indexes]
  Q[Question] --> R[Retriever]
  I --> R
  R --> S[Ranked source ranges]
  S --> X[Resolve indexed chunks]
  X --> L[Local grounded answer]
  S --> E[Recall at k evaluation]
```

## Project capabilities

- **Lexical retrieval:** BM25 indexes for code, Markdown, or the combined corpus.
- **Semantic retrieval:** normalized Sentence Transformers embeddings in LanceDB.
- **Hybrid retrieval:** reciprocal-rank fusion of lexical and semantic rankings.
- **Answer generation:** source resolution and grounded context for Qwen.
- **Evaluation:** local Recall@k and the external Moulinette workflow.
- **Caching:** SQLite storage of completed retrieval results.
- **HTTP API:** FastAPI search and answer endpoints with health checking.

## Documentation

Start with [installation](Installation.md), then follow [usage](Usage.md).
The [architecture](Architecture.md) page explains the components and data flow.
The [API reference](reference/http-api.md), [CLI reference](reference/cli.md),
and [performance results](Performance.md) cover public interfaces and recorded
measurements.
