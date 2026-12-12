"""Load and persist incremental indexing state."""

import json
from dataclasses import dataclass
from pathlib import Path

from src.models import RagMode

from .index_vector import validate_vector_index

MANIFEST_VERSION = 2


@dataclass(frozen=True)
class ManifestChanges:
    changed_files: set[str]
    affected_files: set[str]
    full_chunk_rebuild: bool
    full_vector_rebuild: bool


def get_manifest_changes(
    current_manifest: dict[str, str],
    previous_manifest: dict[str, str],
    chunks_file: Path,
    mode: RagMode,
    vector_index_file: Path | None,
) -> ManifestChanges:
    """Compare source manifests and determine which indexes need rebuilding."""
    changed_files = {
        path
        for path, digest in current_manifest.items()
        if previous_manifest.get(path) != digest
    }
    deleted_files = set(previous_manifest) - set(current_manifest)
    full_chunk_rebuild = not previous_manifest or not chunks_file.is_file()
    full_vector_rebuild = (
        mode in (RagMode.SEMANTIC, RagMode.HYBRID)
        and (
            full_chunk_rebuild
            or vector_index_file is None
            or not validate_vector_index(vector_index_file)
        )
    )
    return ManifestChanges(
        changed_files=changed_files,
        affected_files=changed_files | deleted_files,
        full_chunk_rebuild=full_chunk_rebuild,
        full_vector_rebuild=full_vector_rebuild,
    )


def load_manifest(
    manifest_file: Path,
    mode: RagMode,
    max_chunk_size: int,
) -> dict[str, str]:
    """Load compatible source hashes or return an empty manifest."""
    if not manifest_file.is_file():
        return {}
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(
            f"Warning: invalid index manifest '{manifest_file}': "
            f"{error}. Rebuilding indexes."
        )
        return {}
    if not isinstance(data, dict):
        print(
            f"Warning: invalid index manifest '{manifest_file}'. "
            "Rebuilding indexes."
        )
        return {}
    if data.get("version") != MANIFEST_VERSION:
        return {}
    if data.get("mode") != mode.value:
        return {}
    if data.get("max_chunk_size") != max_chunk_size:
        return {}

    source_files = data.get("source_files")
    if not isinstance(source_files, dict) or not all(
        isinstance(path, str) and isinstance(digest, str)
        for path, digest in source_files.items()
    ):
        print(
            f"Warning: invalid source entries in index manifest "
            f"'{manifest_file}'. Rebuilding indexes."
        )
        return {}
    return source_files


def save_manifest(
    manifest_file: Path,
    manifest: dict[str, str],
    mode: RagMode,
    max_chunk_size: int,
) -> None:
    """Persist the current source manifest."""
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(
            {
                "version": MANIFEST_VERSION,
                "mode": mode.value,
                "max_chunk_size": max_chunk_size,
                "source_files": manifest,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
