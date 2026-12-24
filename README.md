*Created as part of the 42 curriculum by molahrac.*
# RAG Against the Machine


![Rag 42 banner](https://raw.githubusercontent.com/mirr-x/42-CC-1337/refs/heads/main/images/Rag.png)

![Code a simple RAG from scratch](https://cdn-gcs.ngxson.com/nuiblog2/2024/10/1730295080894_c8e71c38.jpg)

A local Retrieval-Augmented Generation system for Python and Markdown source
code. It chunks a corpus, builds lexical, semantic, or hybrid indexes, retrieves
source ranges, generates grounded answers, and measures Recall@k.

## Documentation

Full setup, architecture, commands, configuration, project plans, and
performance details are maintained in the
[project Wiki](https://github.com/mirr-x/42-RAG_against_the_machine/wiki).

- [Installation](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/Installation)
- [Usage](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/Usage)
- [Architecture](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/Architecture)
- [Configuration](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/Configuration)
- [Performance](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/Performance)
- [Project phases](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/PLAN)

## Quick Start

```bash
cd rag_against_the_machine
make install
make prepare-corpus
make prepare-datasets
make index
make help
```

Requirements:

- Python 3.10+
- `uv`
- A prepared source corpus
- Public datasets

## Common Commands

```bash
# Search one question
uv run python -m src search \
  --query "How does the OpenAI server work?" \
  --k 5

# Search the documentation dataset
make run-search_dataset_docs K=5

# Generate documentation answers
make run-answer-dataset_docs K=5

# Run tests and lint checks
make test
make lint
```

## Key Results

- Indexed 24,479 chunks.
- Documentation Recall@5: **85.0%**.
- Code Recall@5: **87.9%**.
- Local answer quality: **71.5 / 91 points**.

Detailed measurements and design decisions are in
[Performance](https://github.com/mirr-x/42-RAG_against_the_machine/wiki/Performance).

## AI Usage

AI tools assisted with repetitive code, test ideas, lint fixes, debugging, and
documentation structure. Project requirements, tests, commands, and evaluation
output remain the verification authority.
