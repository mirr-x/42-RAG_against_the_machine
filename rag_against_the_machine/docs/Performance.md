# Performance

## Retrieval Performance

Retrieval was evaluated with Moulinette using the top 10 results and a maximum
context length of 2,000 characters. There were 99 code questions and 100
documentation questions.

Recall@k is the average fraction of expected source spans found in the top `k`
results. Hybrid combines lexical and semantic search; semantic uses embeddings.

### Retrieval Evaluation Using Code-Dataset Questions

| Method | Search scope | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---:|---:|---:|---:|
| Lexical | Code chunks only | 55.6% | 81.8% | 87.9% | 89.9% |
| Lexical | Code and documentation | 52.5% | 77.8% | 80.8% | 86.9% |
| Hybrid | Code and documentation | 49.5% | 76.8% | 81.8% | 88.9% |
| Hybrid | Code chunks only | 55.6% | 81.8% | 86.9% | **90.9%** |
| Semantic | Code and documentation | 35.4% | 51.5% | 55.6% | 64.6% |

### Retrieval Evaluation Using Documentation-Dataset Questions

| Method | Search scope | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---:|---:|---:|---:|
| Lexical | Documentation chunks only | 69.0% | 83.0% | 87.0% | **90.0%** |
| Lexical | Code and documentation | 63.0% | 77.0% | 82.0% | 83.0% |
| Hybrid | Code and documentation | 60.0% | 77.0% | 81.0% | 88.0% |
| Hybrid | Documentation chunks only | 59.0% | 80.0% | 85.0% | 90.0% |
| Semantic | Code and documentation | 45.0% | 64.0% | 70.0% | 78.0% |

Best Recall@10: code, **90.9%** with filtered hybrid search; documentation,
**90.0%** with filtered lexical or hybrid search. Semantic search is global.

## Answer-Generation Quality

The table shows answer quality by retrieval setup. Scores: correct = 1,
incomplete = 0.5, incorrect = 0.

| Method | lexical Search scope | Correct | Incomplete | Incorrect | Score |
|---|---|---:|---:|---:|---:|
| Lexical | Separate chunks (Code alone) / (Docs alone) | 66 | 11 | 14 | **71.5 / 91 (78.57%)** |
| Lexical | combined chunks (Code + Docs) | Null | Null | Null | Null |
| Hybrid | Separate chunks (Code alone) / (Docs alone) | Null | Null | Null | Null |
| Hybrid | combined chunks (Code + Docs) | Null | Null | Null | Null |
| Semantic | use vector search | Null | Null | Null | Null |

`Null` means that setup was not tested for answer generation.

Retrieval is the stronger stage of the pipeline. Answer generation is less
accurate because the local 0.6B model can produce vague, incomplete, or
unsupported details.

## Design Decisions

- BM25 provides fast, deterministic lexical retrieval.
- Python and Markdown use separate chunking strategies.
- Character offsets preserve exact source ranges.
- Pydantic models define JSON contracts between pipeline stages.
- The answer model is loaded once per process or batch.
- Incremental indexing uses SHA-256 corpus hashes.
- Local evaluation is separate from Moulinette.

## Challenges

The hardest parts were preserving exact character offsets, handling code
identifiers consistently, resolving retrieved spans, and keeping generated
context within the model token limit.

Recall is sensitive to file paths and overlapping ranges. The local evaluator
uses a 0.05 IoU threshold; Moulinette remains the official grading authority.
