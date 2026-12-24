# Performance

## Retrieval Performance

The system indexed **24,479 chunks** and returned valid source results for
both evaluation datasets.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Code | 99 | 55.6% | 81.8% | 87.9% | 89.9% |
| Documentation | 100 | 69.0% | 84.0% | 85.0% | 89.0% |

At `k=10`, the retriever identified at least one relevant source for 89.9%
of code questions and 89.0% of documentation questions.

Retrieval completed approximately 12 seconds for the 99 code questions and
3 seconds for the 100 documentation questions.

| Dataset | Required Recall@5 | Measured Recall@5 | Result |
|---|---:|---:|---|
| Code | 50% | 87.9% | Passed |
| Documentation | 80% | 85.0% | Passed |

## Answer-Generation Quality

Answer generation was evaluated on a 91-question dataset using this scale:

- Correct answer: 1 point
- Incomplete answer: 0.5 points
- Incorrect answer: 0 points

| Outcome | Questions | Total points |
|---|---:|---:|
| Correct | 66 | 66.0 |
| Incomplete | 11 | 5.5 |
| Incorrect | 14 | 0.0 |
| **Overall** | **91** | **71.5 / 91 (78.57%)** |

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

## Resources

- [vLLM documentation](https://docs.vllm.ai/)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://google.github.io/python-fire/)
- [Python AST](https://docs.python.org/3/library/ast.html)
- [Information Retrieval](https://app.notion.com/p/Information-Retrieval-IR-3cbe6e3c12ea80c9b7bdf2fa0f51af70)
- [BM25](https://denim-bosworth-b13.notion.site/09_bm25-3d1e6e3c12ea80349c11cb6d5246f961?source=copy_link)
- [Retrieval-Augmented Generation](https://denim-bosworth-b13.notion.site/18_RAG-3d1e6e3c12ea802e9a51f4e8b93cfc10?source=copy_link)
- [Recall@K](https://denim-bosworth-b13.notion.site/28_Recall-K-3d3e6e3c12ea80f18471e6a9fbd438ad?source=copy_link)
- [Hybrid Retrieval](https://denim-bosworth-b13.notion.site/35_Hybrid_retrieval-3d5e6e3c12ea80fc933cd419aa713eed?source=copy_link)
- [Caching](https://denim-bosworth-b13.notion.site/37_Caching-3d6e6e3c12ea8045905ae277c23b95c8?source=copy_link)
