# Project Layout

The main Python package and documentation live under
`rag_against_the_machine/`.

## Source

- `src/chunking/`: Python and Markdown chunkers
- `src/indexing/`: lexical and vector index construction
- `src/retrieval/`: retrieval orchestration
- `src/generation/`: answer generation
- `src/evaluation/`: Recall@k evaluation
- `src/cache/`: SQLite cache
- `src/vectorstore/`: LanceDB integration
- `src/api/`: FastAPI application
- `src/cli/`: command-line interface
- `src/models.py`: Pydantic data models

## Tests

Tests are organized by subsystem under `tests/`.

## Documentation

`docs/` contains Zensical sources. `zensical.toml` defines the site navigation
and theme. `docs/tutorials/markdown/` contains the project tutorials.
