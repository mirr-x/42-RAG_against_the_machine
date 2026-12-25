# Usage

Run commands through the Python module or use the Makefile shortcuts.

For HTTP endpoints and request/response details, see the [HTTP API tutorial
and reference](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/5-bonus_http_api).

```bash
uv run python -m src <command> [options]
```

```bash
DESCRIPTION
    CLI for the RAG system

COMMANDS
    COMMAND is one of the following:

     answer
       Answer a question and print StudentSearchResultsAndAnswer JSON.

     answer_dataset
       Generate answers for student search results and save them.

     evaluate
       Evaluate retrieval results against a reference dataset.

     index
       Index the documentation and code corpus

     search
       Search the index and print a StudentSearchResults JSON object.

     search_dataset
       Answer questions from a dataset and save the results to a file
```


## Build an Index

```bash
uv run python -m src index --max_chunk_size 2000 --mode lexical
```

Supported modes are `lexical`, `semantic`, and `hybrid`.

## Search One Question

```bash
uv run python -m src search \
  --query "How does the OpenAI server work?" \
  --k 5 \
  --mode lexical
```

This prints a `StudentSearchResults` JSON object containing one search result
and exact source character ranges.

## Search a Dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions \
  --chunk_type markdown
```

Use `dataset_code_public.json` and `--chunk_type code` for code questions.
The output filename matches the input dataset filename.

## Generate an Answer

```bash
uv run python -m src answer \
  --question "How does the OpenAI server work?" \
  --k 5 \
  --context markdown
```

## Generate Answers for a Dataset

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory \
  data/output/search_results_and_answer/UnansweredQuestions
```

## Evaluate Search Results

```bash
uv run python -m src evaluate \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path \
  data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Or use Makefile shortcuts:

```bash
make run-search_dataset_docs K=5
make run-search_dataset_code K=5
make run-answer-dataset_docs K=5
make run-answer-dataset_code K=5
make run-moulinette K=5
```
