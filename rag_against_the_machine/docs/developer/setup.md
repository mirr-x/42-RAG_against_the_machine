# Development Setup

## Requirements

- Python 3.10 or newer
- `uv`
- A prepared corpus and public datasets

## Install

```bash
cd rag_against_the_machine
uv sync
make prepare-corpus
make prepare-datasets
```

Zensical 0.1.8 is a development dependency:

```bash
uv add --dev "zensical==0.1.8"
```

## Preview documentation

```bash
uv run zensical serve
```

## Build documentation

```bash
uv run zensical build
```
