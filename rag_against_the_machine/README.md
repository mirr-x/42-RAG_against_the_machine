*This project has been created as part of the 42 curriculum by molahrac.*

# RAG Against the Machine

![Rag 42 banner](https://raw.githubusercontent.com/mirr-x/42-CC-1337/refs/heads/main/images/Rag.png)

![Code a simple RAG from scratch](https://cdn-gcs.ngxson.com/nuiblog2/2024/10/1730295080894_c8e71c38.jpg)

## Description

A local Retrieval-Augmented Generation system for the vLLM codebase. It
chunks Python and Markdown sources, indexes them with BM25, retrieves relevant
source ranges, and asks `Qwen/Qwen3-0.6B` to answer from that evidence.

```text
data/raw/vllm-0.10.1
  -> chunking (.py / .md)
  -> BM25 index
  -> top-k source retrieval
  -> answer generation
  -> recall@k evaluation
```

## System Architecture

- `src/chunking/` handles Python and Markdown files.
- `src/indexing/` builds and saves BM25 indexes.
- `src/retrieval/` ranks and returns source locations.
- `src/generation/` builds evidence context and generates answers.
- `src/evaluation/` calculates local Recall@k.
- `src/models.py` validates data exchanged between stages.
- `src/cli/` provides the Python Fire command-line interface.

Each source is represented by an exact file path and character range:

```json
{
  "file_path": "data/raw/vllm-0.10.1/docs/usage/faq.md",
  "first_character_index": 0,
  "last_character_index": 1565
}
```

## Instructions

### Requirements

- Python 3.10 or later
- `uv`
- vLLM data in `data/raw/vllm-0.10.1/`
- Public datasets in `data/datasets/`

### Installation

```bash
make install
make prepare-vllm
make prepare-datasets
make index
```

`make install` runs `uv sync`. The maximum chunk size is configurable through
`index --max_chunk_size`; the default and maximum accepted value is 2000.

### Commands

All commands use the project module:

```bash
uv run python -m src <command> [options]
```

| Command | Purpose |
|---|---|
| `index --max_chunk_size <int>` | Chunk and index the corpus |
| `search --query <text> --k <int>` | Search one question |
| `search_dataset --dataset_path <path> --k <int> --save_directory <dir>` | Search a dataset |
| `answer --question <text> --k <int>` | Answer one question |
| `answer_dataset --student_search_results_path <path> --save_directory <dir>` | Answer a search-results dataset |
| `evaluate --student_search_results_path <path> --dataset_path <path>` | Report local Recall@k |

Makefile shortcuts are also available:

```bash
make run-search_dataset_docs K=5
make run-search_dataset_code K=5
make run-moulinette_docs K=5
make run-moulinette_code K=5
make run-answer-dataset_docs K=5
make run-answer-dataset_code K=5
make test
```

## Example Usage

```bash
# Search one question
uv run python -m src search \
  --query "How does the OpenAI server work?" \
  --k 5

# Search a complete dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions \
  --chunk_type markdown

# Answer one question
uv run python -m src answer \
  --question "What is a multimodal model?" \
  --k 5 \
  --context markdown

# Evaluate student search results
make evaluate \
  STUDENT_SEARCH_RESULTS_PATH=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  DATASET_PATH=data/datasets/AnsweredQuestions/dataset_docs_public.json
```

## Chunking Strategy

Python files are parsed with `ast`. Functions, async functions, classes,
nested definitions, and module-level statements produce separate code chunks
where possible. Original character offsets and source metadata are preserved.

Markdown files are split around headings and then at paragraph, line, or word
boundaries. Heading title, heading level, and character offsets are retained.

Oversized chunks are not emitted: the configured limit is enforced for both
chunk types.

## Retrieval Method

Retrieval uses BM25 from `rank-bm25`. Queries and source text share the same
tokenizer, including underscore and CamelCase identifier handling for code.

The persisted indexes include separate code and Markdown BM25 indexes plus a
unified index. `search_dataset` processes every question and writes a
`StudentSearchResults` JSON file.

BM25 is fast and deterministic on CPU. It works especially well for technical
names and exact identifiers, while semantic or hybrid retrieval would be useful
for strongly paraphrased questions.

## Answer Generation

Answer generation uses `Qwen/Qwen3-0.6B` with Hugging Face Transformers.
Retrieved snippets are formatted as labeled evidence and passed to a grounded
system prompt.

The model loads once per batch, runs on CPU, uses greedy decoding, and limits
context to the model token budget. Missing evidence should produce an explicit
unavailable answer instead of invented source details.

## Performance Analysis

### Retrieval performance

The system indexed **24,479 chunks** and returned valid source results for
both evaluation datasets. Retrieval was evaluated at multiple cutoff values:

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Code | 99 | 55.6% | 81.8% | 87.9% | 89.9% |
| Documentation | 100 | 69.0% | 84.0% | 85.0% | 89.0% |

At `k=10`, the retriever identified at least one relevant source for 89.9%
of code questions and 89.0% of documentation questions.

Both result files were accepted by the evaluation service. Retrieval
completed 99 code questions in approximately 12 seconds and 100 documentation
questions in approximately 3 seconds.

| Dataset | Required Recall@5 | Measured Recall@5 | Result |
|---|---:|---:|---|
| Code | 50% | 87.9% | Passed |
| Documentation | 80% | 85.0% | Passed |

### Answer-generation quality

Answer generation was evaluated on a 91-question dataset using the following
partial-credit scale:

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
unsupported details when multiple relevant sources are provided.

## Design Decisions

- BM25 was chosen because it is lightweight and satisfies the lexical retrieval
  requirement.
- Python and Markdown use separate chunkers because their structure is
  different.
- Character offsets are preserved for exact source and recall validation.
- Pydantic models define JSON boundaries between pipeline stages.
- The answer model is loaded once for batch generation.
- Incremental indexing stores SHA-256 file hashes in
  `data/processed/index_manifest.json`; changed files are rechunked and deleted
  files are removed. BM25 is rebuilt from the merged chunk set, while vector
  records for changed or deleted files are replaced incrementally.
- Local evaluation is separate from Moulinette, which remains the authority for
  official retrieval scores.

## Challenges Faced

The hardest parts were preserving exact character offsets, handling code
identifiers consistently, resolving retrieved spans back to chunks, and keeping
generated context within the model token limit.

Recall was sensitive to file paths and overlapping ranges. The local evaluator
uses the subject threshold of 0.05 IoU; Moulinette is not imported or called by
the project code.

## Resources

- [vLLM documentation](https://docs.vllm.ai/)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://google.github.io/python-fire/)
- [Python AST](https://docs.python.org/3/library/ast.html)
- [Information Retrieval (IR)](https://app.notion.com/p/Information-Retrieval-IR-3cbe6e3c12ea80c9b7bdf2fa0f51af70)
- [Documents, Queries, and Relevance](https://denim-bosworth-b13.notion.site/02_documents_queries_relevance-3cce6e3c12ea80cbb4b5f368ad352bb5?source=copy_link)
- [Tokenization and Preprocessing](https://denim-bosworth-b13.notion.site/03_tokenization_preprocessing-3cee6e3c12ea800eba38e408a99c6f78?source=copy_link)
- [Inverted Index](https://denim-bosworth-b13.notion.site/04_inverted_index-3cee6e3c12ea80669931c1075561057e?source=copy_link)
- [Term Frequency (TF)](https://denim-bosworth-b13.notion.site/05_term_frequency_tf-3cee6e3c12ea80038f24c3e87ce60b37?source=copy_link)
- [TF-IDF](https://denim-bosworth-b13.notion.site/08_tf_idf-3d0e6e3c12ea80679c28ffac843a1992?source=copy_link)
- [BM25](https://denim-bosworth-b13.notion.site/09_bm25-3d1e6e3c12ea80349c11cb6d5246f961?source=copy_link)
- [Code-Aware Chunking](https://denim-bosworth-b13.notion.site/11_Code-Aware-Chunking-3d1e6e3c12ea80e68f4cc7a87e96964c?source=copy_link)
- [Keyword Search vs. Semantic Search](https://denim-bosworth-b13.notion.site/14_Keyword_Search_vs-_Semantic-Search-3d1e6e3c12ea8073827ffb0726fad44d?source=copy_link)
- [BM25 vs. Embeddings: A Comparative Analysis](https://denim-bosworth-b13.notion.site/BM25-vs-Embeddings-A-Comparative-Analysis-3d1e6e3c12ea8088bce3c212d97cc09b?source=copy_link)
- [Retrieval-Augmented Generation (RAG)](https://denim-bosworth-b13.notion.site/18_RAG-3d1e6e3c12ea802e9a51f4e8b93cfc10?source=copy_link)
- [Context Construction](https://denim-bosworth-b13.notion.site/20_Context_construction-3d1e6e3c12ea8068a12cd7bc4ae0f718?source=copy_link)
- [Hallucination - Faithfulness](https://denim-bosworth-b13.notion.site/23_Hallucination_-_faithfulness-3d2e6e3c12ea80ff8bf8c01d0ebc8bb6?source=copy_link)
- [Source Citation - Provenance](https://denim-bosworth-b13.notion.site/24_Source_citation-provenance-3d2e6e3c12ea805e93a0e2761b39d64b?source=copy_link)
- [Pydantic Data Models for the RAG Pipeline](https://denim-bosworth-b13.notion.site/25_Pydantic_data_models_for_the_RAG_pipeline-3d2e6e3c12ea80f992e7c52f46e1f083?source=copy_link)
- [RAG Datasets](https://denim-bosworth-b13.notion.site/26_RAG_datasets-3d2e6e3c12ea80539dacee0b1fff923c?source=copy_link)
- [Ground Truth - Relevance Judgments](https://denim-bosworth-b13.notion.site/27_Ground_truth_-_relevance_judgments-3d3e6e3c12ea80ddbc80dd323d61db62?source=copy_link)
- [Recall@K](https://denim-bosworth-b13.notion.site/28_Recall-K-3d3e6e3c12ea80f18471e6a9fbd438ad?source=copy_link)
- [Latency - Throughput](https://denim-bosworth-b13.notion.site/31_Latency_-_throughput-3d3e6e3c12ea8055a419e37135410aa0?source=copy_link)
- [Baseline, Measurement, and Improvement](https://denim-bosworth-b13.notion.site/33_Baseline-measure-improve-3d5e6e3c12ea80b2b876f48f7ddb6138?source=copy_link)
- [Evaluation Metrics for RAG](https://denim-bosworth-b13.notion.site/33_Baseline-measure-improve-3d5e6e3c12ea809fa25af75b8ce85303?source=copy_link)
- [Query Expansion](https://denim-bosworth-b13.notion.site/34_Query_expansion-3d5e6e3c12ea80fb8db2c0abe07014cc?source=copy_link)
- [Hybrid Retrieval](https://denim-bosworth-b13.notion.site/35_Hybrid_retrieval-3d5e6e3c12ea80fc933cd419aa713eed?source=copy_link)
- [Reranking](https://denim-bosworth-b13.notion.site/36_Reranking-3d6e6e3c12ea809f9291d715fc685c62?source=copy_link)
- [Caching](https://denim-bosworth-b13.notion.site/37_Caching-3d6e6e3c12ea8045905ae277c23b95c8?source=copy_link)

## AI Usage

AI tools assisted with repetitive code, test ideas, lint fixes, debugging, and
README structure. The subject, tests, local commands, and Moulinette output were
used as checkpoints rather than accepting generated code or metrics without
verification.
