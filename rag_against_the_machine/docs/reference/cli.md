# CLI Reference

The CLI is implemented with Python Fire and exposed through
`uv run python -m src`.

## Index

```bash
uv run python -m src index --max_chunk_size 2000 --mode lexical
```

Makefile shorthand:

```bash
make index MODE=lexical MAX_CHUNK_SIZE=2000
```

## Search

```bash
make search QUERY="How does the OpenAI server work?" K=5 MODE=lexical
```

Search a dataset:

```bash
make run-search_dataset_code K=10 MODE=lexical
make run-search_dataset_docs K=10 MODE=lexical
```

## Answer

```bash
make answer \
  QUESTION="How does the OpenAI server work?" \
  K=5 \
  MODE=lexical
```

The answer command accepts `CONTEXT=code` or `CONTEXT=markdown` to restrict
context when the selected mode supports filtering.

## Evaluation

```bash
make evaluate \
  STUDENT_SEARCH_RESULTS_PATH=data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  DATASET_PATH=data/datasets/AnsweredQuestions/dataset_code_public.json
```

## Development

```bash
make test
make lint
make help
```
