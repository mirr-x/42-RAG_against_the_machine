# Zensical Documentation Plan

## Goal and Audit Basis

Build a searchable, navigable Zensical site around the current RAG implementation, retaining the useful existing guides and tutorials. Keep one authoritative page for each topic: overview pages should link to detailed guides rather than copy their content.

This plan is based on the repository README, `docs/`, `src/`, `tests/`, `pyproject.toml`, `uv.lock`, `Makefile`, `scripts/`, `report2`, and the currently available data/index artifacts. The repository already has Zensical in the development dependency group, but does not yet have `zensical.toml` or a Zensical `index.md` homepage. The installed command supports `zensical serve` and `zensical build`.

The prepared data currently includes 24,479 chunks (20,920 code and 3,559 Markdown), BM25/vector index artifacts, a hybrid-mode manifest with a 2,000-character chunk size, and answered/unanswered public datasets. No student-result JSON files are currently retained under `data/output`, and there is no current `data/eval` directory. Treat recorded metrics as historical results unless the corresponding search outputs and evaluation command are saved again.

## Proposed Folder Structure

Preserve existing files and paths in the first documentation pass. Add focused pages in grouped directories, and organize all pages through Zensical navigation. If pages are moved in a later cleanup, leave compatibility pages at old paths so existing links do not break.

```text
docs/
|-- index.md                         # New Zensical landing page; derived from Home.md and README
|-- Home.md                          # Existing overview retained as a short compatibility/link page
|-- Installation.md                  # Existing installation guide, corrected against Makefile
|-- Usage.md                         # Existing CLI guide, linked to current references
|-- Architecture.md                  # Existing module overview, expanded with Mermaid diagrams
|-- Configuration.md                 # Existing settings/path reference, corrected and completed
|-- Performance.md                   # Existing canonical benchmark tables; no duplicate results page
|-- _Sidebar.md                      # Legacy GitHub Wiki navigation; preserve as source, not Zensical nav
|-- _Footer.md                       # Legacy Wiki footer; preserve useful external links in site footer
|-- zensical-documentation-plan.md   # This plan
|-- guides/
|   |-- ingestion-and-indexing.md     # New current guide: corpus, chunks, manifest, BM25/vector indexes
|   |-- chunking.md                   # New focused guide: Python AST and Markdown chunk rules/offsets
|   |-- retrieval.md                  # New guide: BM25, semantic, hybrid, filtering, fusion, cache flow
|   |-- generation.md                 # New current guide: source resolution, context trimming, Qwen
|   `-- evaluation.md                 # New methodology guide; points to Performance.md for results
|-- reference/
|   |-- cli.md                        # New CLI reference generated/checked against Fire and Makefile
|   |-- http-api.md                   # Reuse docs/references/API-Reference.md content
|   |-- caching.md                    # Reuse docs/references/Caching.md content
|   |-- embeddings.md                 # Reuse docs/references/Embeddings-and-Semantic-Search.md content
|   `-- data-formats.md               # New Pydantic/dataset/result JSON contract reference
|-- developer/
|   |-- setup.md                      # New development environment workflow
|   |-- testing.md                    # New test/lint and test-scope guide
|   |-- project-layout.md             # New source/test ownership map, linked from Architecture
|   `-- contributing.md               # New contribution workflow, limited to established repo practices
|-- tutorials/
|   |-- index.md                      # Reuse Tutorials.md as the local tutorial landing page
|   |-- project-phases.md             # Reuse PLAN.md
|   |-- mandatory/
|   |   |-- phase4-retrieval.md       # Reuse current Phase 4 tutorial
|   |   |-- phase5-answer-generation.md
|   |   `-- phase6-evaluation.md
|   `-- bonuses/
|       |-- incremental-indexing.md   # Reuse Bonus 3 tutorial
|       |-- caching.md                # Reuse Bonus 4 tutorial
|       |-- http-api.md                # Reuse Bonus 5 tutorial
|       `-- http-api-lifecycle.md      # Reuse API lifecycle tutorial
`-- tutorials/html-bonus-tutorial.zip # Keep in repository; exclude from generated site
```

The tree shows the desired information architecture, not a request to move files now. Existing tutorial Markdown can stay at its present `docs/tutorials/markdown/...` paths and be referenced from `nav`; path cleanup is optional and should happen only with compatibility links in place.

## Proposed Navigation

1. **Project**
   - Home
   - Getting Started: Installation, Quick Start (Usage), Configuration
   - Architecture
2. **Technical Guides**
   - Ingestion and Indexing
   - Chunking
   - Retrieval
   - Embeddings and Semantic Search
   - Answer Generation and Context
3. **Reference**
   - CLI
   - HTTP API
   - Data Formats
   - Cache
4. **Evaluation**
   - Methodology
   - Results and Benchmarks (existing Performance page)
5. **Tutorials**
   - Project Phases
   - Mandatory: Retrieval, Answer Generation, Evaluation
   - Bonuses: Incremental Indexing, Caching, HTTP API, API Resource Lifecycle
6. **Developers**
   - Development Setup
   - Project Layout
   - Testing
   - Contributing
7. **External**
   - Repository and original Wiki pages, using absolute GitHub URLs

Use local page paths for links within the Zensical site. Keep full absolute URLs for GitHub Wiki and other external pages. This gives Zensical resolvable internal navigation while retaining the existing Wiki destinations for readers who need the original hosted tutorial pages.

## Page Contents and Existing-Page Integration

| Planned page | Content and source of truth |
|---|---|
| `index.md` | Short introduction, supported capabilities, technologies, installation/quick-start links, and the end-to-end flow. Derive facts from README and `Home.md`; do not copy the full README. Keep `Home.md` as a brief compatibility page linking to the new homepage. |
| `Installation.md` | Reuse current guide. Correct commands against Makefile: the target is `make prepare-corpus`, not `make prepare-vllm`; explain `make install`, data archives, optional Moulinette, index modes, and path overrides. |
| `Usage.md` | Reuse current guide and CLI examples. Cross-link the CLI and API references. Confirm each command/flag against `src/cli/cli.py` and Makefile before publishing. |
| `Configuration.md` | Reuse current path table from `src/config.py`; document supported CLI/Make variables and mode behavior. Clarify that `chunk_type` works for lexical/hybrid paths but is not supported by semantic mode. |
| `Architecture.md` | Reuse the existing module list and source representation. Add the architecture Mermaid diagram below and link each module group to a guide. Distinguish public source references from internal chunk content. |
| `guides/ingestion-and-indexing.md` | Explain archive preparation, recursive corpus scan, SHA-256 manifest, incremental decisions, JSONL chunk persistence, and separate index build behavior for lexical, semantic, and hybrid modes. Sources: `scripts/prepare-*.sh`, `src/indexing/`, `src/chunking/chuncking.py`. |
| `guides/chunking.md` | Explain Python AST handling (functions, classes, nested definitions, module statements), Markdown heading/paragraph splitting, size cap in characters, metadata, offsets, and overlap behavior. Sources: `src/chunking/python.py`, `src/chunking/markdown.py`, tests. State the actual inclusive end-offset convention and resolve its mismatch with evaluator range math before claiming exact equivalence. |
| `guides/retrieval.md` | Explain separate code/Markdown/unified BM25 indexes; query tokenization including underscores/CamelCase; Markdown pseudo-relevance feedback; vector nearest-neighbor lookup; hybrid reciprocal-rank fusion; type filtering; and the global semantic limitation. Sources: `src/indexing/index_lexical.py`, `src/retrieval/`, `src/vectorstore/db.py`. |
| `guides/generation.md` | Explain source resolution, XML-like evidence formatting, context trimming to fit the token budget, `Qwen/Qwen3-0.6B`, CPU execution, greedy decoding, unavailable-answer policy, and batch model reuse. Sources: `src/generation/`. Avoid promising an answer-quality guarantee. |
| `guides/evaluation.md` | Explain answered/unanswered inputs, question IDs, reference sources, local macro Recall@k, exact path matching and IoU threshold, top-k cutoff, Moulinette as external official evaluation, and the difference between local and Moulinette procedures. Link to `Performance.md` for results. |
| `Performance.md` | Retain the existing comparison tables as the single result location. Include mode, scope (filtered/global), dataset size, `k`, context limit, metric, and provenance for every row. Do not copy these tables to README or another results page. |
| `reference/cli.md` | New reference from Fire CLI signatures and Makefile targets: commands, defaults, flags, `MODE`, `K`, `MAX_CHUNK_SIZE`, output files, and command examples. Do not list README targets absent from the current Makefile. |
| `reference/http-api.md` | Reuse `docs/references/API-Reference.md`. Ensure current routes are `POST /api/v1/rag/search`, `POST /api/v1/rag/answer`, and `GET /health`; mention interactive `/docs`, `/openapi.json`, actual fields (`query`, `k`, `mode`, `chunk_type`), and actual status/error behavior. The local tutorial's shorter `/search` and `/answer` routes and older answer fields are not the current API contract. |
| `reference/caching.md` | Reuse `docs/references/Caching.md`. Describe current `SqlCache` SQLite storage and query-key inputs from `src/cache/cache.py` and `src/retrieval/retriever.py`. Keep Bonus 4 as a historical implementation walkthrough; it refers to old modules and an LRU BM25 cache not present in current code. |
| `reference/embeddings.md` | Reuse `docs/references/Embeddings-and-Semantic-Search.md`. Explain Sentence Transformers `all-MiniLM-L6-v2`, normalized embeddings, LanceDB persistence, vector-index update/reuse, and semantic-filtering limitation. Verify commands against index mode behavior. |
| `reference/data-formats.md` | New schemas/examples for `RagDataset`, answered/unanswered questions, `StudentSearchResults`, `MinimalSource`, chunk metadata, and answer results. Source of truth: `src/models.py` and `src/api/schemas.py`. Clearly distinguish character offsets, IDs, and required fields. |
| `tutorials/index.md` | Reuse `docs/tutorials/markdown/Tutorials.md`, but put all local tutorial pages into Zensical navigation. Preserve absolute Wiki links for original hosted versions rather than duplicating their content in overview prose. |
| `tutorials/project-phases.md` | Reuse `PLAN.md`. It accurately marks phases 2-9 complete; describe it as project history, not the current implementation reference. |
| Mandatory tutorials | Retain Phase 4/5/6 as build-along history. Their current prose contains earlier paths/signatures and some unfinished checklist items. Add a brief historical/tutorial note and update inaccurate code/API names when this is approved; keep the deeper concepts and learning sequence. |
| Bonus tutorials | Retain all local bonus guides and link them from the Tutorials index. Bonus 3 remains useful for the manifest workflow; Bonus 4 and Bonus 5 need explicit historical-version notes or targeted corrections because implementation paths, caching details, API routes/fields, and error codes have drifted. API lifecycle tutorial should be reconciled with `app.state.retriever` (singular dictionary) and `app.state.generation` in current code. |
| Developer pages | New pages based on actual `pyproject.toml`, `Makefile`, tests, and source layout. Include Python/uv setup, `uv sync`, `make test`, `make lint`, test commands, module ownership, and a contribution checklist. No repository-level `CONTRIBUTING.md` is present; do not invent review/branch policies. |
| Legacy navigation/footer | Translate useful `_Sidebar.md` organization into Zensical `nav`. `_Footer.md` is a one-line Wiki navigation/footer; preserve its useful links in the site footer only if needed, and do not publish it as a standalone content page. |

### Existing tutorials that must not be lost

The local tutorial set includes Phase 4 Retrieval, Phase 5 Answer Generation, Phase 6 Evaluation, Bonus 3 Incremental Indexing, Bonus 4 Caching, Bonus 5 HTTP API, and HTTP API Resource Lifecycle, plus `PLAN.md` and `Tutorials.md`. Add every Markdown page to an explicit Zensical navigation section. Keep the existing files during migration; if paths are changed later, leave compatibility stubs and update all inbound links. The downloaded `docs/tutorials/html-bonus-tutorial.zip` should remain in the repository but be excluded from the generated site unless it is intentionally unpacked and its contents are reviewed.

## Evaluation Content and Verified Results

### Methodology to document

- Public answered and unanswered datasets each have code and documentation variants; the recorded evaluation counts are 99 code questions and 100 documentation questions.
- Search output is joined to answered references by `question_id`.
- Local `src/evaluation/evaluation.py` calculates a question-level fraction of expected sources found in the first `k` retrieved sources, then averages those question recalls. Matching requires the exact file path and source-range IoU at least `0.05`.
- Moulinette accepts student search-results JSON and the corresponding answered dataset. Recorded runs use `k=10` and maximum context length 2,000 characters. Label these as Moulinette results, not local evaluator results.
- Explain Recall@1/3/5/10 in plain language. Do not add Precision, MRR, latency, or generation metrics unless they are measured and their method is documented.

### Results recorded in `docs/Performance.md` and `report2`

These are recorded comparison values; exact raw student result files are not currently retained, so the future site should label the provenance and rerun/save artifacts before presenting them as freshly reproducible.

| Evaluated question set | Retrieval mode and scope | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---:|---:|---:|---:|
| Code (99) | Lexical, code chunks only | 55.6% | 81.8% | 87.9% | 89.9% |
| Code (99) | Lexical, code + documentation | 52.5% | 77.8% | 80.8% | 86.9% |
| Code (99) | Hybrid, code + documentation | 49.5% | 76.8% | 81.8% | 88.9% |
| Code (99) | Hybrid, code chunks only | 55.6% | 81.8% | 86.9% | 90.9% |
| Code (99) | Semantic, code + documentation | 35.4% | 51.5% | 55.6% | 64.6% |
| Documentation (100) | Lexical, documentation chunks only | 69.0% | 83.0% | 87.0% | 90.0% |
| Documentation (100) | Lexical, code + documentation | 63.0% | 77.0% | 82.0% | 83.0% |
| Documentation (100) | Hybrid, code + documentation | 60.0% | 77.0% | 81.0% | 88.0% |
| Documentation (100) | Hybrid, documentation chunks only | 59.0% | 80.0% | 85.0% | 90.0% |
| Documentation (100) | Semantic, code + documentation | 45.0% | 64.0% | 70.0% | 78.0% |

The reported answer-generation result is 66 correct, 11 incomplete, and 14 incorrect from 91 answers, or 71.5/91 (78.57%) using 1/0.5/0 partial credit. The repository does not retain those answer outputs or a per-mode breakdown. Preserve this as one attributed, aggregate result only after confirming its run configuration; do not copy it into multiple pages or fabricate per-type/mode scores. The README's earlier single-mode-unspecified results conflict with the more detailed tables (notably docs Recall@3/5/10); resolve provenance before choosing any one as a headline.

## Proposed Zensical Configuration

Create `zensical.toml` at the project root only after plan approval. The syntax below follows Zensical's current TOML format. Replace the `site_url` placeholder with the actual published URL before enabling deployment features that rely on it.

```toml
[project]
site_name = "RAG Against the Machine"
site_description = "Architecture, usage, evaluation, and developer documentation for the local RAG system."
site_url = "https://<owner>.github.io/<repository>/"
docs_dir = "docs"
site_dir = "site"
nav = [
  "index.md",
  { "Getting Started" = [
    { "Installation" = "Installation.md" },
    { "Usage" = "Usage.md" },
    { "Configuration" = "Configuration.md" },
  ] },
  { "Project" = [
    { "Architecture" = "Architecture.md" },
    { "Ingestion and Indexing" = "guides/ingestion-and-indexing.md" },
    { "Chunking" = "guides/chunking.md" },
    { "Retrieval" = "guides/retrieval.md" },
    { "Embeddings" = "reference/embeddings.md" },
    { "Answer Generation" = "guides/generation.md" },
  ] },
  { "Reference" = [
    { "CLI" = "reference/cli.md" },
    { "HTTP API" = "reference/http-api.md" },
    { "Data Formats" = "reference/data-formats.md" },
    { "Caching" = "reference/caching.md" },
  ] },
  { "Evaluation" = [
    { "Methodology" = "guides/evaluation.md" },
    { "Results and Benchmarks" = "Performance.md" },
  ] },
  { "Tutorials" = [
    { "Tutorial Overview" = "tutorials/markdown/Tutorials.md" },
    { "Project Phases" = "tutorials/markdown/PLAN.md" },
    { "Phase 4: Retrieval" = "tutorials/markdown/mandatory/phase4-Retrieval-and-Search.md" },
    { "Phase 5: Answer Generation" = "tutorials/markdown/mandatory/phase5-Answer-Generation.md" },
    { "Phase 6: Evaluation" = "tutorials/markdown/mandatory/phase6-Evaluation.md" },
    { "Bonus 3: Incremental Indexing" = "tutorials/markdown/bonus/3-bonus_Incremental_Indexing.md" },
    { "Bonus 4: Caching" = "tutorials/markdown/bonus/4-bonus_caching.md" },
    { "Bonus 5: HTTP API" = "tutorials/markdown/bonus/5-bonus_http_api.md" },
    { "HTTP API Lifecycle" = "tutorials/markdown/bonus/http_api_resource_lifecycle.md" },
  ] },
  { "Developers" = [
    { "Development Setup" = "developer/setup.md" },
    { "Project Layout" = "developer/project-layout.md" },
    { "Testing" = "developer/testing.md" },
    { "Contributing" = "developer/contributing.md" },
  ] },
]
exclude_docs = """
tutorials/html-bonus-tutorial.zip
"""

[project.theme]
features = [
  "navigation.sections",
  "navigation.path",
  "toc.follow",
]
```

The exact nav paths should be adjusted only if a later approved migration changes file locations. Zensical already exists in the dev dependency group, so the plan does not call for adding another package. The generated `site/` directory should be excluded from version control during implementation; do not commit downloaded corpora, vector indexes, caches, or model artifacts as website assets.

## Architecture Diagrams and Visuals

### End-to-end component diagram

Use a Mermaid flowchart in `Architecture.md` to show supported paths and shared components:

```mermaid
flowchart LR
  C[Python and Markdown corpus] --> P[Chunkers: Python AST and Markdown]
  P --> J[Persisted chunks JSONL]
  J --> I[Indexing and manifest]
  I --> B[BM25 indexes: code, docs, unified]
  I --> E[Sentence Transformer embeddings]
  E --> V[LanceDB vector index]
  Q[Question] --> R[Retriever]
  B --> R
  V --> R
  R --> M[SQLite query cache]
  R --> S[Ranked source paths and offsets]
  S --> X[Resolve source ranges to chunks]
  X --> K[Trimmed evidence context]
  K --> L[Qwen3-0.6B]
  L --> A[Grounded answer]
  S --> EV[Local Recall@k or Moulinette]
  G[CLI] --> R
  H[FastAPI] --> R
  G --> L
  H --> L
```

Review directionality before publishing: the cache is used inside `Retriever.query`; source resolution and answer generation happen after retrieval; evaluation consumes saved search output and reference data and is not an LLM stage.

### Additional diagrams/workflows

- **Index lifecycle:** archive preparation -> recursive scan and hash manifest -> chunk unchanged/changed files -> BM25/vector build or update -> persisted chunk/index artifacts.
- **Query sequence:** CLI or API -> mode-specific `Retriever` -> cache hit/miss -> BM25, vector, or RRF ranking -> optional chunk-type filtering -> sources.
- **Answer sequence:** source references -> exact chunk resolution -> evidence blocks -> token-budget trimming -> prompt/model -> `MinimalAnswer`.
- **Evaluation flow:** unanswered questions -> search-results JSON -> compare against answered references by ID/path/span -> macro Recall@k or Moulinette.
- Use small actual JSON examples for `MinimalSource`, answered/unanswered records, search output, and answer output. Avoid screenshots of terminal logs as a substitute for accessible text tables.
- If Mermaid rendering is unsupported by the selected Zensical configuration, use a maintained SVG/PNG source diagram or enable and test the documented Mermaid Markdown extension; do not leave raw Mermaid fences displayed as code.

## Documentation Gaps and Accuracy Checks

1. **Correct examples against the implementation.** README mentions targets such as `make prepare-vllm` and `make run-moulinette_docs`/`make run-moulinette_code`, which are absent from the current Makefile. Use `make prepare-corpus`, `make run-moulinette`, and actual CLI commands instead. README also says oversized chunks are not emitted; chunkers split oversized content and Markdown may overlap chunks.
2. **Document all retrieval modes accurately.** Semantic and hybrid retrieval are implemented, not future work. Explain that semantic mode cannot filter by chunk type; hybrid filters lexical results and filters semantic candidates after a global vector top-k search.
3. **Correct route and request details.** Current API prefix is `/api/v1/rag`, answer request fields are `query` and `chunk_type`, and the API returns `201` for successful search/answer requests. Existing Bonus 5 instructions describe older paths/fields/statuses.
4. **Correct cache tutorial drift.** Current implementation is `src/cache/cache.py::SqlCache` plus query-key logic in `Retriever`; the Bonus 4 tutorial describes a different module and an in-memory LRU loader. Keep the tutorial's concepts but label historical steps and point to the current reference.
5. **Reconcile evaluator tutorial.** Phase 6 uses `is_correct_source`/`run_evaluate`, while implementation exports `is_matching_source`/`evaluate`. Some tutorial checklist items remain unchecked despite partial test coverage. Preserve the educational plan but distinguish planned requirements from current status.
6. **Clarify offsets.** Chunkers store inclusive `last_character_index` values, while evaluator overlap arithmetic appears half-open. Explain the stored convention, audit boundary cases, and correct or qualify the matching description before treating the metric as exact.
7. **Keep benchmark provenance.** Separate lexical/hybrid/semantic, global/filtered scope, code/docs question sets, run `k`, context length, date/revision, and evaluator. Resolve README-vs-Performance score differences and the answer-generation run configuration. Do not publish unsupported precision, latency, or per-mode answer metrics.
8. **Add maintainer material from real practices only.** There is no top-level contribution guide. Document existing commands (`uv sync`, `make test`, `make lint`) and test organization; have maintainers approve any policy about branches, PR review, release/versioning, support, or deployment before documenting it.
9. **Publishing setup is absent.** No Zensical config or deployment workflow is present. Choose and verify the final hosting URL, `site_url`, build command, and hosting workflow after the documentation plan is approved.

## Implementation Order After Approval

1. Add the Zensical config and homepage, and preview the unmodified existing pages to surface broken relative links.
2. Add the missing guides/reference/developer pages; use existing docs and source code as their content sources rather than copying blocks into multiple pages.
3. Update inaccuracies in existing docs/tutorials while retaining the original learning steps and adding compatibility links if paths change.
4. Reconcile benchmark provenance and save reproducible result artifacts or a dated evaluation record; update one canonical `Performance.md` table.
5. Validate internal links, navigation, Mermaid rendering, desktop/mobile layout, and strict build; only then select and configure publishing.

No website implementation, file reorganization, or edits beyond this plan are included in the current task. Implementation waits for explicit approval.