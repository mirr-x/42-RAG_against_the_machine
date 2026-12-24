# Installation

## Requirements

- Python 3.10 or later
- `uv`
- A source-code and documentation corpus archive
- The public answered and unanswered datasets
- Moulinette only for official evaluation

## Install Dependencies

From the project directory:

```bash
make install
```

This runs `uv sync` and installs the runtime and development dependencies.

## Prepare the Corpus

Place a codebase archive in `data/downloads`:

```text
data/downloads/vllm-0.10.1.zip
```

Then extract it:

```bash
make prepare-corpus
```

The default archive and directory names are only defaults. Use `CORPUS_ARCHIVE`
and `CORPUS_DIR` to select another codebase or location.


## Prepare the Datasets

Place `datasets_public.zip` at:

```text
data/downloads/datasets_public.zip
```

Then run:

```bash
make prepare-datasets
```

Archive preparation is implemented in the `scripts/` directory. Make targets
pass the configured archive and output paths to these scripts.

Preparation scripts detect already-prepared files and skip extraction.
Missing archives produce a clear error instead of creating partial setup:

- `prepare-corpus` requires the configured code and docs subdirectories.
- `prepare-datasets` requires both answered and unanswered dataset folders.
- `prepare-moulinette` is optional unless you run official Moulinette evaluation.

## Prepare Moulinette for Official Evaluation

Moulinette is not required for installation, indexing, search, answers,
tests, or linting. It is needed only for official evaluation:

```bash
make prepare-moulinette
make run-moulinette K=10
```

Place `moulinette.zip` at:

```text
data/downloads/moulinette.zip
```

Override `MOULINETTE_ARCHIVE`, `DOWNLOAD_DIR`, or `MOULINETTE` if your files
are stored elsewhere.

## Build the Index

```bash
make index
```

The default retrieval mode is lexical and the default maximum chunk size is
`2000` characters.

```bash
make index MODE=lexical MAX_CHUNK_SIZE=2000
make index MODE=semantic
make index MODE=hybrid
```

## Customize Data Paths

Archive and extraction paths can be overridden on any Makefile command:

```bash
make prepare-corpus \
  CORPUS_DIR=/path/to/corpus/vllm-0.10.1 \
  CORPUS_ARCHIVE=/path/to/codebase.zip \
  CORPUS_CODE_SUBDIR=vllm \
  CORPUS_DOCS_SUBDIR=docs

make prepare-datasets \
  DATASETS_ARCHIVE=/path/to/datasets.zip \
  DATASETS_EXTRACT_DIR=/path/to/extracted-datasets
```

Run `make help` to list path variables. `DOWNLOAD_DIR`, `RAW_DATA_DIR`,
`DATASET_DIR`, `SEARCH_RESULTS_DIR`, and `ANSWER_RESULTS_DIR` can also be
overridden.

## Run Tests and Linting

```bash
make test
make lint
```
