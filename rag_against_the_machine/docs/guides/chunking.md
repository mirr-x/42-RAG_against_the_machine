# Chunking

The chunkers preserve the original source text and character offsets while
splitting it into retrieval units.

## Python chunks

Python sources are parsed with the standard-library `ast` module. Code chunk
metadata includes the symbol name, symbol type, signature, parent context, and
start and end lines.

## Markdown chunks

Markdown files are split around headings and safe text boundaries. Chunk
metadata includes the heading title, heading level, and start and end lines.

## Character offsets

The chunk models expose `first_character_index` and `last_character_index`.
The current chunkers store source-range offsets; boundary behavior should be
audited before defining exact inclusive or exclusive range semantics.

## Maximum size

The `MAX_CHUNK_SIZE` Makefile value and `--max_chunk_size` CLI option set the
maximum target size in characters. Oversized content is split rather than
discarded.

See [data formats](../reference/data-formats.md) for Pydantic models.
