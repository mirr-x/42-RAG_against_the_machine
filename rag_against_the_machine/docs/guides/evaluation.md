# Evaluation

The project has a local evaluator and an external Moulinette evaluation
workflow.

## Local evaluation

The local evaluator loads search results and an answered reference dataset,
joins records by `question_id`, checks exact file paths and source-range
overlap, and reports average Recall@k.

```bash
make evaluate \
  STUDENT_SEARCH_RESULTS_PATH=data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  DATASET_PATH=data/datasets/AnsweredQuestions/dataset_code_public.json
```

## Moulinette

Moulinette performs the external grading workflow:

```bash
make run-moulinette K=10 MAX_CONTEXT_LENGTH=2000
```

Moulinette results should be labeled separately from local evaluator results.

## Provenance

Recorded benchmark tables are historical runs. Save the search output,
reference revision, mode, scope, `k`, and context limit before presenting a
result as freshly reproducible.
