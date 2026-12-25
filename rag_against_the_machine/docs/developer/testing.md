# Testing

Run the complete test suite:

```bash
make test
```

Or run pytest directly:

```bash
uv run pytest
```

Run linting and type checks:

```bash
make lint
```

The Makefile runs flake8 and mypy. Tests under `tests/` are excluded from those
lint and type-check settings.
