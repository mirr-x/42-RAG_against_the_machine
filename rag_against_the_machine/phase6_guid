# Phase 6 plan: Evaluation

The project already defines the required Pydantic models in `src/models.py`:

- `MinimalSource`
- `AnsweredQuestion`
- `RagDataset`
- `StudentSearchResults`

The Fire CLI is in `src/cli/cli.py`, and `src/__main__.py` already converts
common application errors into readable CLI errors. Add local evaluation only;
the official score is produced by the provided Moulinette.

## Step 1: Add the evaluator  DONE

Create `src/evaluation/evaluation.py` with two small functions:

```text
is_correct_source(expected, retrieved) -> bool
run_evaluate(student_search_results_path, dataset_path) -> float
```

Use the existing models. Do not duplicate their definitions or import, run, or
otherwise call the Moulinette.

## Step 2: Match source locations

A retrieved source matches an expected source only when:

1. Their `file_path` values are exactly equal.
2. The intersection-over-union (IoU) of their character ranges is at least
   `0.05`.

Calculate:

```text
intersection = max(0, min(expected.end, retrieved.end)
                      - max(expected.start, retrieved.start))
union = max(expected.end, retrieved.end)
        - min(expected.start, retrieved.start)
iou = intersection / union
```

If `union <= 0`, the sources do not match. Do not award credit for a matching
range in a different file.

## Step 3: Calculate Recall@k

In `run_evaluate`:

1. Load and validate the results JSON as `StudentSearchResults`.
2. Load and validate the reference JSON as `RagDataset`.
3. Use only reference questions that are `AnsweredQuestion` instances and
   index them by `question_id`.
4. For each search result with a matching reference question and at least one
   expected source, compare the expected sources against only the first
   `results.k` retrieved sources.
5. Count each expected source once if any of those retrieved sources matches.
6. Compute that question's recall as `matched expected sources / expected
   sources`, then average the per-question recalls.
7. Skip results with no matching answered reference question or no expected
   sources. If no questions remain to score, raise a clear `ValueError`.

Print the number of evaluated questions and `Recall@k` as a percentage, then
return the average as a float. Use the `k` stored in the validated results;
do not hard-code a value.

## Step 4: Add the evaluate CLI command

Add `evaluate` to `CLI` in `src/cli/cli.py`, delegating to `run_evaluate`.
Both paths must be required, configurable arguments:

```bash
uv run python -m src evaluate \
  --student_search_results_path path/to/student_results.json \
  --dataset_path path/to/answered_dataset.json
```

Do not hard-code dataset names or directories. Keep the official grading flow
separate: the evaluator runs Moulinette on search results and the answered
dataset, not this local command.

## Step 5: Handle invalid inputs

- [x] Report clear errors for missing files.
- [x] Report clear errors for unreadable files and malformed JSON.
- [x] Report clear errors when data fails Pydantic validation.
- [ ] Report invalid source ranges clearly.
- [ ] Report a clear error when no questions can be evaluated.
- [ ] Let the existing CLI error handling display application errors.
- [ ] Do not silently return a score or catch all exceptions.
- [ ] Add type annotations and documentation to all functions.
- [ ] Ensure the evaluation module passes the project's flake8 and mypy checks.

## Step 6: Add focused tests

Add tests that verify:

- A source matches only for the exact same path and IoU `>= 0.05`.
- Non-overlapping ranges and zero-width unions do not match.
- Recall uses at most the first `k` retrieved sources.
- Multiple expected sources are each counted once, even if several retrieved
  sources overlap one expected source.
- The final score is the average of question-level recalls.
- Unanswered or source-less reference questions are skipped.
- Malformed inputs and zero evaluable questions produce clear errors.
- The CLI accepts the two paths and prints the evaluation report.

Use small temporary JSON files and source spans; do not load the model or invoke
Moulinette in these tests.

## Phase 6 completion checklist

Run local evaluation with real search output and the matching answered
reference dataset:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Then run the focused tests and project checks:

```bash
uv run pytest
uv run flake8 .
uv run mypy . --warn-return-any --warn-unused-ignores \
  --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```

The official subject targets are at least 80% Recall@5 for documentation and
50% Recall@5 for code. Measure both dataset types with the Moulinette during
official evaluation; the local command is for development and debugging.
