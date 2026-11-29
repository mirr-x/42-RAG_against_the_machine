*This project has been created as part of the 42 curriculum by <login1>[, <login2>[, <login3>[...]]].*

# RAG Against the Machine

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

Measured in the current workspace:

- Full indexing: 22,235 chunks in 36.42 seconds.
- 100 documentation questions: 15.78 seconds.
- 99 code questions: 35.50 seconds.
- Unit tests: 45 passing.

Official Moulinette Recall@5:

| Dataset | Recall@5 | Minimum |
|---|---:|---:|
| Documentation | 82.0% | 80% |
| Code | 87.9% | 50% |

Both result files were accepted as valid.

## Design Decisions

- BM25 was chosen because it is lightweight and satisfies the lexical retrieval
  requirement.
- Python and Markdown use separate chunkers because their structure is
  different.
- Character offsets are preserved for exact source and recall validation.
- Pydantic models define JSON boundaries between pipeline stages.
- The answer model is loaded once for batch generation.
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
- [Pydantic](https://docs.pydantic.dev/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://google.github.io/python-fire/)
- [Python AST](https://docs.python.org/3/library/ast.html)

## AI Usage

AI tools assisted with repetitive code, test ideas, lint fixes, debugging, and
README structure. The subject, tests, local commands, and Moulinette output were
used as checkpoints rather than accepting generated code or metrics without
verification.
