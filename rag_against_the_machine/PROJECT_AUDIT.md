# RAG Against the Machine - Subject Audit Report

Audit date: 2026-11-29

## Executive Summary

The mandatory RAG pipeline is substantially implemented and the measured
retrieval thresholds pass. The project is **not yet submission-ready** because
the required README and .gitignore are missing, the Makefile lacks `run` and
`debug`, repository-wide lint currently fails, and the single-query `search`
and `answer` commands do not return the required JSON models.

## Verified Status

| Area | Status | Evidence |
|---|---|---|
| Python 3.10+ project | Pass | `pyproject.toml` requires Python >=3.10 |
| uv package manager | Pass | `pyproject.toml` and `uv.lock` are at the repository root |
| Pydantic data models | Pass | Existing models cover the required structures |
| Python Fire CLI | Pass | Fire exposes the required commands |
| tqdm progress bars | Pass | Indexing and batch retrieval/answer operations use tqdm |
| Qwen/Qwen3-0.6B | Pass | Answer generation uses the required model on CPU |
| BM25 retrieval | Pass | Rank-BM25 indexes are persisted in `data/processed/bm25.pkl` |
| Python chunking | Pass | AST-based code chunking is implemented |
| Markdown chunking | Pass | Heading-aware Markdown chunking is implemented |
| Chunk limit | Pass | Code and Markdown chunking enforce the 2000-character limit |
| Indexing time | Pass | Measured at 36.42 seconds |
| Retrieval throughput | Pass | 100 docs took 15.78 seconds; 99 code took 35.50 seconds |
| Docs Recall@5 | Pass | 82.0% with Moulinette; required 80% |
| Code Recall@5 | Pass | 87.9% with Moulinette; required 50% |
| Unit tests | Pass | 45 tests pass |
| Mypy baseline | Pass | 19 source files pass the project mypy flags |
| Makefile `lint` | Fail | Repository-wide flake8 reports a line-length error |
| README | Missing | No root `README.md` |
| `.gitignore` | Missing | No root `.gitignore` |
| Makefile `run` | Missing | Mandatory Makefile rule is absent |
| Makefile `debug` | Missing | Mandatory Makefile rule is absent |
| Single-query `search` JSON | Missing | It prints source text instead of `StudentSearchResults` JSON |
| Single-query `answer` JSON | Missing | It prints source text and answer text instead of `MinimalAnswer` JSON |

## Mandatory Parts

### 1. Indexing

Status: **Covered**

- Python and Markdown use separate chunking implementations.
- `max_chunk_size` is configurable and rejected outside `1..2000`.
- BM25 is persisted under `data/processed/`.
- The corpus index contains 22,235 chunks in the verified build.
- Full indexing took 36.42 seconds, below the 5-minute limit.

Remaining concern: repository-wide lint must pass before submission.

### 2. Retrieval

Status: **Covered**

- BM25 is implemented for code, Markdown, and unified corpora.
- Top-k retrieval is implemented.
- `search_dataset` loads Pydantic datasets and writes structured JSON.
- Output paths and dataset paths are configurable.
- Search has typed, code, and unified index selection.
- 100 documentation questions completed in 15.78 seconds.
- 99 code questions completed in 35.50 seconds.

Official results:

- Docs: Recall@1 64.0%, Recall@3 78.0%, Recall@5 82.0%.
- Code: Recall@1 55.6%, Recall@3 81.8%, Recall@5 87.9%.

Both Moulinette result files report `Student data is valid: True`.

### 3. Answer Generation

Status: **Functionally covered, CLI contract incomplete**

The implementation:

- Uses `Qwen/Qwen3-0.6B`.
- Loads the model once and reuses it for batch generation.
- Applies a grounding prompt.
- Limits prompt context to `MAX_CONTEXT_TOKENS`.
- Generates `MinimalAnswer` objects.
- Writes `StudentSearchResultsAndAnswer` JSON in `answer_dataset`.
- Preserves question IDs and retrieved sources.

A single-answer smoke test successfully generated:

> “A multimodal model is a model that can process and understand multiple
> types of data, such as text and images, at the same time.”

However, the single-query `answer` command prints source lines and answer text
instead of printing a Pydantic `MinimalAnswer` JSON object.

### 4. Pydantic Models

Status: **Covered**

The project defines the source, search, answer, unanswered, answered, and
dataset models in `src/models.py`.

One cleanup item: the model module should use one consistent import style and
keep only required fields unless extra fields are intentionally added.

### 5. CLI

Status: **Mostly covered**

Exposed commands include:

- `index`
- `search`
- `search_dataset`
- `answer`
- `answer_dataset`
- `evaluate`

Missing or incomplete requirements:

1. `search` must print `StudentSearchResults` JSON for a single query.
2. `answer` must print `MinimalAnswer` JSON for a single query.
3. Search and answer JSON must contain no extra source or timing text on
   stdout.
4. Degenerate inputs should not produce traceback output or fallback results.

The existing `__main__.py` catches known application errors and exits cleanly,
but it also catches a broad `Exception`. The project also has broad `Exception`
handlers in the corpus chunkers. These should be narrowed to the actual
expected exceptions.

### 6. Evaluation

Status: **Covered**

- Exact file paths are required.
- The local evaluator uses 0.05 IoU.
- Invalid character ranges raise clear errors.
- `k <= 0` is rejected.
- Missing, malformed, and Pydantic-invalid inputs report clear errors.
- Empty evaluable datasets raise an error.
- Recall is computed per question and macro-averaged.
- The official Moulinette flow is separate and is not imported or called by
  the local evaluator.

The evaluator test file covers source matching, Recall@k, missing files,
malformed JSON, and invalid ranges.

### 7. Makefile

Status: **Partially covered**

Present:

- `install`
- `clean`
- `lint`
- `prepare-datasets`
- `prepare-vllm`
- `index`
- `search`
- `evaluate`
- search, answer, and Moulinette targets
- `test`

Missing mandatory rules:

- `run`
- `debug`

The `lint` rule exists but currently fails because repository-wide flake8
reports this repository issue:

- `src/retrieval/retrieval.py:114`: line exceeds 79 characters.

Before submission, run `make lint` until it exits successfully.

### 8. README

Status: **Missing**

No root `README.md` currently exists. It must be in English and include:

- An italicized first line naming the project authors/logins using the exact
  subject format.
- Description
- Instructions
- Resources
- AI usage description
- System architecture
- Chunking strategy
- Retrieval method
- Performance analysis
- Design decisions
- Challenges faced
- Example usage

### 9. `.gitignore`

Status: **Missing**

Add a root `.gitignore` for at least:

- `.venv/`
- `__pycache__/`
- `.pytest_cache/`
- `.mypy_cache/`
- `data/`
- `tmp/`
- model/cache directories
- generated output directories

Large data files, model weights, and generated outputs must not be submitted.

## Submission Layout

Covered:

- `src/`
- `pyproject.toml`
- `uv.lock`
- `data/raw/`
- `data/processed/`
- `data/datasets/`
- `Makefile`

Missing:

- Root `README.md`
- Root `.gitignore`

## Bonus Part

No bonuses are currently implemented:

- Semantic embeddings: not found.
- Hybrid retrieval: not found.
- Incremental indexing: not found.
- Caching: not found.
- Local HTTP API: not found.

Bonuses are optional and should not be attempted until all mandatory gaps are
closed.

## Prioritized Remaining Work

### Priority 1: Submission blockers

1. Add the required root `README.md`.
2. Add the root `.gitignore`.
3. Add Makefile `run` and `debug` rules.
4. Fix repository-wide flake8 failure and rerun `make lint`.
5. Return valid JSON from single-query `search`.
6. Return valid JSON from single-query `answer`.

### Priority 2: Robustness cleanup

7. Remove the temporary `# delete me using agent` comment.
8. Narrow broad `Exception` handlers.
9. Add or improve missing public docstrings.
10. Verify malformed JSON, missing index, missing source, k=0, and empty query
   behavior through CLI tests.

### Priority 3: Optional

11. Add a bonus only after mandatory validation.

## Final Verdict

The retrieval, answer-generation, evaluation, models, batch CLI, indexing,
performance, and test implementation are substantially complete.

The project is **functionally strong but not mandatory-submission-ready** until
the README, `.gitignore`, Makefile rules, lint failure, and JSON output contracts
are fixed.
