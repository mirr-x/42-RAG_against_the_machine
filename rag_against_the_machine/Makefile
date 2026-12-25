UV ?= uv
K ?= 10
MAX_CHUNK_SIZE ?= 2000
MODE ?= lexical
MAX_CONTEXT_LENGTH ?= 2000
QUERY ?= what is a multimodal model?

DATA_DIR ?= data
DOWNLOAD_DIR ?= $(DATA_DIR)/downloads
RAW_DATA_DIR ?= $(DATA_DIR)/raw
DATASET_DIR ?= $(DATA_DIR)/datasets
SEARCH_RESULTS_DIR ?= $(DATA_DIR)/output/search_results/UnansweredQuestions
ANSWER_RESULTS_DIR ?= $(DATA_DIR)/output/search_results_and_answer/UnansweredQuestions

CORPUS_DIR ?= $(RAW_DATA_DIR)/vllm-0.10.1
CORPUS_EXTRACT_DIR ?= $(patsubst %/,%,$(dir $(CORPUS_DIR)))
CORPUS_ARCHIVE ?= $(DOWNLOAD_DIR)/vllm-0.10.1.zip
CORPUS_CODE_SUBDIR ?= vllm
CORPUS_DOCS_SUBDIR ?= docs
DATASETS_ARCHIVE ?= $(DOWNLOAD_DIR)/datasets_public.zip
DATASETS_EXTRACT_DIR ?= $(DOWNLOAD_DIR)/datasets_public
DATASETS_PUBLIC_DIR ?= $(DATASETS_EXTRACT_DIR)/datasets_public/public

MOULINETTE_ARCHIVE ?= $(DOWNLOAD_DIR)/moulinette.zip
MOULINETTE_FEDORA ?= $(DOWNLOAD_DIR)/moulinette-fedora
MOULINETTE_UBUNTU ?= $(DOWNLOAD_DIR)/moulinette-ubuntu
MOULINETTE ?= $(shell \
	if [ -x ./moulinette ]; then echo ./moulinette; \
	elif [ -x ./moulinette-ubuntu ]; then echo ./moulinette-ubuntu; \
	elif [ -x "$(MOULINETTE_FEDORA)" ]; then echo "$(MOULINETTE_FEDORA)"; \
	elif [ -x "$(MOULINETTE_UBUNTU)" ]; then echo "$(MOULINETTE_UBUNTU)"; \
	else echo "$(MOULINETTE_FEDORA)"; fi)

help:
	@printf '%s\n' \
		"RAG Against the Machine - Makefile Commands" \
		"" \
		"Installation:" \
		"  Read docs/Installation.md before first setup" \
		"" \
		"Setup:" \
		"  install                  Install project dependencies" \
		"  prepare-corpus           Prepare the source code and documentation" \
		"  prepare-datasets         Extract public datasets" \
		"  prepare-moulinette       Prepare the Moulinette executable" \
		"" \
		"RAG Workflow:" \
		"  index [MODE=...]         Chunk and build the index" \
		"  search [MODE=...]        Search one question" \
		"  answer [CONTEXT=...]     Generate one answer" \
		"  run-search_dataset_code  Search the code dataset" \
		"  run-search_dataset_docs  Search the documentation dataset" \
		"  run-answer-dataset_code  Generate code-dataset answers" \
		"  run-answer-dataset_docs  Generate documentation-dataset answers" \
		"" \
		"Evaluation:" \
		"  evaluate                 Evaluate local search results" \
		"  run-moulinette [K=...]   Run official Moulinette evaluation" \
		"  evo                      Prepare and run the complete pipeline" \
		"" \
		"Development:" \
		"  run                      Start the CLI" \
		"  debug                    Start the CLI in the debugger" \
		"  test                     Run pytest" \
		"  lint                     Run flake8 and mypy" \
		"  docs                     Serve Zensical documentation" \
		"  docs-build               Build Zensical documentation" \
		"  clean                    Remove generated caches" \
		"" \
		"Common overrides:" \
		"  MODE=lexical|semantic|hybrid" \
		"  K=<number>  MAX_CHUNK_SIZE=<number>" \
		"  CORPUS_DIR=<path>  CORPUS_ARCHIVE=<path>" \
		"  DATA_DIR=<path>  DATASET_DIR=<path>" \
		"  DOWNLOAD_DIR=<path>  MOULINETTE=<path>" \
		""

uv:
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

install: uv
	@UV_LINK_MODE=copy $(UV) sync

run:
	uv run python -m src

debug:
	uv run python -m pdb src/__main__.py

prepare-datasets:
	@./scripts/prepare-datasets.sh \
		"$(DATASETS_ARCHIVE)" "$(DATASETS_EXTRACT_DIR)" \
		"$(DATASETS_PUBLIC_DIR)" "$(DATASET_DIR)"

prepare-moulinette:
	@./scripts/prepare-moulinette.sh \
		"$(MOULINETTE_ARCHIVE)" "$(DOWNLOAD_DIR)" "$(MOULINETTE)" \
		"$(MOULINETTE_FEDORA)" "$(MOULINETTE_UBUNTU)"

prepare-corpus:
	@./scripts/prepare-corpus.sh \
		"$(CORPUS_ARCHIVE)" "$(CORPUS_DIR)" "$(CORPUS_EXTRACT_DIR)" \
		"$(CORPUS_CODE_SUBDIR)" "$(CORPUS_DOCS_SUBDIR)"

index: prepare-corpus
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --mode $(MODE)

search:
	uv run python -m src search --query "$(QUERY)" --k $(K) --mode $(MODE)

evaluate:
	@if [ -z "$(strip $(STUDENT_SEARCH_RESULTS_PATH))" ] || \
		[ -z "$(strip $(DATASET_PATH))" ]; then \
		echo 'Error: STUDENT_SEARCH_RESULTS_PATH and DATASET_PATH are required.' >&2; \
		echo 'Usage: make evaluate STUDENT_SEARCH_RESULTS_PATH=path/to/results.json DATASET_PATH=path/to/answered_dataset.json' >&2; \
		exit 2; \
	fi
	uv run python -m src evaluate \
		--student_search_results_path "$(STUDENT_SEARCH_RESULTS_PATH)" \
		--dataset_path "$(DATASET_PATH)"

run-search_dataset_code: prepare-datasets
	uv run python -m src search_dataset \
		--dataset_path $(DATASET_DIR)/UnansweredQuestions/dataset_code_public.json \
		--k $(K) \
		--save_directory $(SEARCH_RESULTS_DIR) \
		--chunk_type code \
		--mode $(MODE)

run-search_dataset_docs: prepare-datasets
	uv run python -m src search_dataset \
		--dataset_path $(DATASET_DIR)/UnansweredQuestions/dataset_docs_public.json \
		--k $(K) \
		--save_directory $(SEARCH_RESULTS_DIR) \
		--chunk_type markdown \
		--mode $(MODE)

answer:
	@if [ -z "$(strip $(QUESTION))" ]; then \
		echo 'Error: QUESTION is required. Usage: make answer QUESTION="your question" MODE="your_mode"' >&2; \
		exit 2; \
	fi
	uv run python -m src answer \
		--question "$(QUESTION)" --k $(K) --mode $(MODE) $(if $(strip $(CONTEXT)),--context "$(CONTEXT)",)

run-answer-dataset_code:
	uv run python -m src answer_dataset \
		--student_search_results_path $(SEARCH_RESULTS_DIR)/dataset_code_public.json \
		--save_directory $(ANSWER_RESULTS_DIR) \
		--k $(K)

run-answer-dataset_docs:
	uv run python -m src answer_dataset \
		--student_search_results_path $(SEARCH_RESULTS_DIR)/dataset_docs_public.json \
		--save_directory $(ANSWER_RESULTS_DIR) \
		--k $(K)

run-moulinette: prepare-datasets prepare-moulinette
	$(MOULINETTE) evaluate_student_search_results \
	$(SEARCH_RESULTS_DIR)/dataset_code_public.json \
	$(DATASET_DIR)/AnsweredQuestions/dataset_code_public.json \
	--k $(K) \
	--max_context_length $(MAX_CONTEXT_LENGTH)
	$(MOULINETTE) evaluate_student_search_results \
	$(SEARCH_RESULTS_DIR)/dataset_docs_public.json \
	$(DATASET_DIR)/AnsweredQuestions/dataset_docs_public.json \
	--k $(K) \
	--max_context_length $(MAX_CONTEXT_LENGTH)

evo: prepare-datasets index run-search_dataset_code run-search_dataset_docs run-moulinette

test:
	uv run pytest

lint:
	uv run flake8 . --exclude=.venv,$(DATA_DIR),$(DOWNLOAD_DIR),tests
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs --exclude='(^|/)(\.venv|$(DATA_DIR)|$(DOWNLOAD_DIR)|tests)(/|$$)'

docs:
	uv run zensical serve

docs-build:
	uv run zensical build --clean --strict

clean:
	find . -name '__pycache__' -exec rm -rf {} +
	find . -name '.pytest_cache' -exec rm -rf {} +
	find . -name '.mypy_cache' -exec rm -rf {} +

fclean: clean
	rm -rf $(RAW_DATA_DIR) $(DATASET_DIR) data/cache


.PHONY: help uv install run debug prepare-datasets prepare-moulinette prepare-corpus index search evaluate run-search_dataset_code run-search_dataset_docs answer run-answer-dataset_code run-answer-dataset_docs run-moulinette evo test lint clean