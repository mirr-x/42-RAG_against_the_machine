"""Read and write the persisted chunk corpus."""

from pathlib import Path

from src.models import Chunk


def load_chunks(chunks_file: Path) -> list[Chunk]:
    """Load and validate one JSONL chunk record per line."""
    if not chunks_file.is_file():
        raise FileNotFoundError(
            f"Chunks file does not exist: '{chunks_file}'."
        )

    chunks: list[Chunk] = []
    try:
        with chunks_file.open(encoding="utf-8") as persisted_chunks:
            for line_num, json_record in enumerate(persisted_chunks, start=1):
                if not json_record.strip():
                    continue
                try:
                    chunks.append(Chunk.model_validate_json(json_record))
                except ValueError as error:
                    raise ValueError(
                        f"Invalid chunk at line {line_num} in "
                        f"'{chunks_file}': {error}"
                    ) from error
    except OSError as error:
        raise OSError(
            f"Could not read chunks file '{chunks_file}': {error}"
        ) from error

    if not chunks:
        raise ValueError(f"Chunks file is empty: '{chunks_file}'.")
    return chunks


def write_chunks(chunks_file: Path, chunks: list[Chunk]) -> None:
    """Replace the JSONL chunk corpus with the provided chunks."""
    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    with chunks_file.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(
                chunk.model_dump_json(exclude_none=True) + "\n"
            )
