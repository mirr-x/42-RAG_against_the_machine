# Bonus 3 plan: Incremental Indexing

## Goal

Implement incremental indexing so repeated `index` commands do not rechunk the
entire corpus or rebuild every searchable index when no source file changed.
The implementation should rely on SHA-256 file hashes and the standard library;
a third-party filesystem watcher is not required for this project.

This bonus is complete only if the system can:

- Detect edited, new, and deleted `.py` / `.md` files.
- Rechunk only changed files.
- Remove chunks belonging to deleted files.
- Preserve unchanged chunks and source character offsets.
- Rebuild BM25 and/or vector indexes from the complete updated chunk set.
- Skip chunking and index rebuilding after an unchanged second run.
- Rebuild fully when chunk size or retrieval mode changes.
- Restore the correct state after missing, corrupt, or partial index files.
- Demonstrate the behavior through the existing Fire CLI.

## Current code already provides

- `Indexer.build()` in `src/indexing/indexing.py`.
- SHA-256 corpus scanning and `index_manifest.json` persistence.
- Per-file chunk helpers:
  - `chunk_python_file()` in `src/chunking/python.py`.
  - `chunk_markdown_file()` in `src/chunking/markdown.py`.
- Separate lexical, semantic, and hybrid index modes.
- BM25 persistence at `data/processed/bm25.pkl`.
- Chunk persistence at `data/processed/chunks.jsonl`.
- Vector persistence under `data/processed/vector_db/`.
- An existing `index` Fire command in `src/cli/cli.py`.
- Incremental and no-change unit tests in `tests/test_indexing.py`.

The remaining work is to harden the implementation and verify real corpus
behavior. It must not be considered complete based only on unit tests or by
adding the manifest without an end-to-end check.

## Step 1: Define a versioned index manifest

Keep `data/processed/index_manifest.json`, but stop storing only file hashes.
Store enough state to determine whether the persisted indexes are compatible.

Recommended shape:

```json
{
  "manifest_version": 1,
  "mode": "lexical",
  "max_chunk_size": 2000,
  "files": {
    "data/raw/vllm-0.10.1/vllm/example.py": "sha256-digest",
    "data/raw/vllm-0.10.1/docs/example.md": "sha256-digest"
  }
}
```

The manifest should include:

- A manifest format version.
- The retrieval mode used for the current indexes.
- The configured maximum chunk size.
- SHA-256 digests for every indexed `.py` and `.md` file.

Use Pydantic or typed dictionaries for validation. Reject malformed manifests
and treat them as a full-reindex request instead of crashing.

## Step 2: Centralize corpus scanning

Keep scanning in `Indexer`, not in the CLI or chunker classes.

For each source file:

1. Verify that the code and documentation roots exist.
2. Recursively find `.py` files under `corpus_code_root`.
3. Recursively find `.md` files under `corpus_docs_root`.
4. Convert each source path to the project-relative path used in `Chunk.file_path`.
5. Read file bytes and calculate a SHA-256 digest.
6. Sort paths for deterministic output.
7. Ignore generated, cache, binary, and unsupported files.

Do not use modification timestamps as the primary change signal. Timestamps
can repeat, remain unchanged after restoration, or differ across copies.

## Step 3: Define the incremental decision

On every `build()` call:

1. Scan the current corpus.
2. Load and validate the previous manifest.
3. Check whether the chunk file and required indexes exist.
4. Check whether mode or `max_chunk_size` changed.
5. Compare the current file hashes with the manifest hashes.
6. If every state matches, load the existing chunks and return immediately.
7. Otherwise, calculate:

```text
changed_files = new or modified source paths
deleted_files = previous paths absent from the current corpus
```

A missing manifest or missing required index always means a full rebuild.

No-change output should clearly report that no source files changed.

## Step 4: Update the chunk corpus

If the manifest or chunk file is missing:

- Run the normal `Chunking.run()` full-corpus process.
- Rewrite `chunks.jsonl`.
- Build all indexes required by the selected mode.

If the corpus and chunk file exist:

- Load all existing `Chunk` records.
- Remove every chunk whose `file_path` is in `changed_files` or `deleted_files`.
- Chunk each changed or newly added file only.
- Add the new file chunks to the remaining chunk list.
- Sort chunks deterministically if stable ordering is important.
- Rewrite `chunks.jsonl` atomically or after validating the complete result.

The existing per-file chunk helpers must preserve:

- Exact project-relative `file_path` values.
- Original character offsets.
- At most 2000 characters per source range.
- Python and Markdown metadata.

## Step 5: Rebuild only the required indexes

For `lexical` mode:

- Rebuild the BM25 index and chunk lookup structures.
- Do not initialize or rebuild the vector index.

For `semantic` mode:

- Rebuild the vector index.
- Do not initialize or rebuild the BM25 index.

For `hybrid` mode:

- Rebuild both BM25 and vector indexes.

Important: an incremental update only skips index construction. Once changed
files are found, rebuild the searchable structures from the complete updated
chunk list. BM25 indexes cannot be safely or efficiently modified one file at a
time in the existing implementation.

## Step 6: Persist state only after success

Save the new manifest only after:

- Chunk writing succeeds.
- The selected index build succeeds.
- No chunk exceeds the configured 2000-character limit.
- The resulting chunk and index data can be loaded again.

Do not write a manifest before indexing completes. Otherwise, a later failed
run will falsely appear incremental and unchanged on the next run.

If a rebuild fails:

- Preserve the previous manifest.
- Preserve the previous chunk and index files where practical.
- Raise a clear CLI/runtime error.

## Step 7: Add edge-case validation

Incremental indexing must handle:

- First index creation.
- Second unchanged run.
- Modified `.py` file.
- Modified `.md` file.
- Added file.
- Deleted file.
- Renamed file.
- Missing chunk file.
- Missing BM25 file.
- Missing vector index directory.
- Corrupt manifest JSON.
- Manifest values with invalid types.
- Changed `mode`.
- Changed `max_chunk_size`.
- Invalid UTF-8 or unreadable source file.
- Python syntax errors.
- Empty corpus root.

For syntax errors or unreadable files, keep the existing graceful behavior:
skip the invalid source and record the scan state only after the rebuild is
known to be valid.

## Step 8: Add focused tests

Add tests to `tests/test_indexing.py`:

- First build creates manifest, chunks, and required index.
- Second build with identical hashes does not call chunking or index building.
- One changed Python file removes old chunks and adds new chunks.
- One changed Markdown file removes old chunks and adds new chunks.
- Added file creates chunks.
- Deleted file removes all chunks for that path.
- Changing `max_chunk_size` forces a full rebuild.
- Changing mode forces a rebuild of the required indexes.
- Missing manifest forces a full rebuild.
- Missing BM25 index forces a rebuild in lexical mode.
- Missing vector index forces a rebuild in semantic mode.
- Corrupt manifest forces a full rebuild instead of crashing.
- Manifest is not updated after a failed index build.
- Project-relative chunk paths remain exact.

Mock `_build_bm25`, `_build_vector_index`, and chunk functions where practical.
Do not make tests depend on downloading a model or indexing the full vLLM tree.

## Step 9: Update the CLI behavior

Keep the existing command:

```bash
uv run python -m src index --max_chunk_size 2000
```

Add no unnecessary Fire options unless a reviewer needs them.

On incremental runs, print concise status:

```text
Incremental ingestion complete. No source files changed.
```

On partial rebuilds, print:

```text
Incremental ingestion complete. Reindexed 3 changed files.
```

On full rebuilds, retain the normal ingestion output for the selected mode.

The CLI must not expose the manifest internals as required user arguments.

## Step 10: Documentation and README updates

Update the [repository README](https://github.com/mirr-x/42-RAG_against_the_machine/blob/main/rag_against_the_machine/README.md) with:

- Incremental indexing architecture.
- The SHA-256 manifest location.
- File hash comparison behavior.
- Changed/deleted file handling.
- Full rebuild conditions.
- Explanation that BM25/embedding indexes are rebuilt from the merged chunk set.
- A note that no filesystem watcher is needed.

Document the current verification results only after rerunning the commands.

## Step 11: Demonstration and verification

Run the following sequence:

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src index --max_chunk_size 2000
```

The first run should create the manifest and indexes.
The second run should report no source changes and should not rechunk or rebuild.

Then change one source file temporarily and run:

```bash
uv run python -m src index --max_chunk_size 2000
```

Verify that:

- Only the changed file appears as a changed source.
- The old chunks for that file are removed.
- New chunks appear in `chunks.jsonl`.
- The BM25 index contains the merged chunk set.
- The manifest is updated after success.

Restore the temporary source change and run indexing once more.

## Completion criteria

The incremental-indexing bonus is complete when:

- [ ] The manifest contains version, mode, chunk size, and source hashes.
- [ ] A second unchanged build performs no chunking or index reconstruction.
- [ ] One changed file is rechunked without replacing unchanged chunks.
- [ ] Deleted files remove all associated chunks.
- [ ] Added files add chunks.
- [ ] Mode or chunk-size changes force full rebuilding.
- [ ] Missing/corrupt state triggers a safe full rebuild.
- [ ] Manifest persistence occurs only after successful rebuilding.
- [ ] Unit tests cover changed, deleted, added, unchanged, and invalid-state cases.
- [ ] `make lint` passes.
- [ ] The complete pytest suite passes.
- [ ] The real `index` command shows a no-change incremental result.
- [ ] README documents the implementation and verification.
