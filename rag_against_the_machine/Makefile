UV := uv
K := 10
MAX_CHUNK_SIZE := 2000
MODE ?= lexical
MAX_CONTEXT_LENGTH := 2000
QUERY ?= what is a multimodal model?
DATASET_DIR := data/datasets
VLLM_DIR := data/raw/vllm-0.10.1
SEARCH_RESULTS_DIR := data/output/search_results/UnansweredQuestions
ANSWER_RESULTS_DIR := data/output/search_results_and_answer/UnansweredQuestions
UNANSWERED_CODE_DATASET := $(DATASET_DIR)/UnansweredQuestions/dataset_code_public.json
UNANSWERED_DOCS_DATASET := $(DATASET_DIR)/UnansweredQuestions/dataset_docs_public.json
MOULINETTE := $(shell if [ -x moulinette ]; then echo moulinette; elif [ -x moulinette-ubuntu ]; then echo moulinette-ubuntu; elif [ -x data/downloads/moulinette-fedora ]; then echo data/downloads/moulinette-fedora; elif [ -x data/downloads/moulinette-ubuntu ]; then echo data/downloads/moulinette-ubuntu; else echo data/downloads/moulinette-fedora; fi)


help:
	@echo "Available commands:"
	@echo "  help"
	@echo "  install"
	@echo "  run"
	@echo "  debug"
	@echo "  prepare-datasets"
	@echo "  prepare-vllm"
	@echo "  index [MODE=hybrid|semantic|lexical]"
	@echo "  search [MODE=hybrid|semantic|lexical]"
	@echo "  evaluate"
	@echo "  run-search_dataset_code"
	@echo "  run-search_dataset_docs"
	@echo "  answer [CONTEXT=code|markdown]"
	@echo "  run-answer-dataset_code"
	@echo "  run-answer-dataset_docs"
	@echo "  prepare-moulinette"
	@echo "  run-moulinette"
	@echo "  evo"
	@echo "  test"
	@echo "  lint"
	@echo "  clean"

uv:
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

install: uv
	@UV_LINK_MODE=copy $(UV) sync

run:
	uv run python -m src

debug:
	uv run python -m pdb src/__main__.py

prepare-datasets:
	@mkdir -p $(DATASET_DIR)/AnsweredQuestions $(DATASET_DIR)/UnansweredQuestions
	@set -e; \
	if [ -f $(DATASET_DIR)/AnsweredQuestions/dataset_code_public.json ] && \
		[ -f $(DATASET_DIR)/AnsweredQuestions/dataset_docs_public.json ] && \
		[ -f $(DATASET_DIR)/UnansweredQuestions/dataset_code_public.json ] && \
		[ -f $(DATASET_DIR)/UnansweredQuestions/dataset_docs_public.json ]; then \
		echo "Datasets are already prepared"; \
	else \
		if [ ! -f data/downloads/datasets_public.zip ]; then \
			echo "Datasets are incomplete; provide data/downloads/datasets_public.zip." >&2; \
			exit 1; \
		fi; \
		mkdir -p data/downloads/datasets_public; \
		unzip -oq data/downloads/datasets_public.zip -d data/downloads/datasets_public; \
		cp data/downloads/datasets_public/datasets_public/public/AnsweredQuestions/*.json $(DATASET_DIR)/AnsweredQuestions/; \
		cp data/downloads/datasets_public/datasets_public/public/UnansweredQuestions/*.json $(DATASET_DIR)/UnansweredQuestions/; \
	fi

prepare-moulinette:
	@set -e; \
	if [ -x "$(MOULINETTE)" ]; then \
		echo "Moulinette is already prepared"; \
	else \
		if [ ! -f data/downloads/moulinette.zip ]; then \
			echo "Moulinette is missing; provide data/downloads/moulinette.zip." >&2; \
			exit 1; \
		fi; \
		unzip -oq data/downloads/moulinette.zip -d data/downloads; \
		chmod +x data/downloads/moulinette-fedora data/downloads/moulinette-ubuntu; \
		if [ ! -x "$(MOULINETTE)" ]; then \
			echo "Moulinette archive did not contain the expected executable." >&2; \
			exit 1; \
		fi; \
	fi

prepare-vllm:
	@set -e; \
	if [ -d $(VLLM_DIR)/vllm ] && [ -d $(VLLM_DIR)/docs ]; then \
		echo "vLLM codebase is already prepared"; \
	else \
		if [ ! -f data/downloads/vllm-0.10.1.zip ]; then \
			echo "vLLM codebase is missing; provide data/downloads/vllm-0.10.1.zip." >&2; \
			exit 1; \
		fi; \
		mkdir -p data/raw; \
		unzip -oq data/downloads/vllm-0.10.1.zip -d data/raw; \
		if [ ! -d $(VLLM_DIR)/vllm ] || [ ! -d $(VLLM_DIR)/docs ]; then \
			echo "vLLM archive did not contain the expected codebase and docs." >&2; \
			exit 1; \
		fi; \
	fi

index: prepare-vllm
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
		--dataset_path $(UNANSWERED_CODE_DATASET) \
		--k $(K) \
		--save_directory $(SEARCH_RESULTS_DIR) \
		--chunk_type code \
		--mode $(MODE)

run-search_dataset_docs: prepare-datasets
	uv run python -m src search_dataset \
		--dataset_path $(UNANSWERED_DOCS_DATASET) \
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
	./$(MOULINETTE) evaluate_student_search_results \
	$(SEARCH_RESULTS_DIR)/dataset_code_public.json \
	$(DATASET_DIR)/AnsweredQuestions/dataset_code_public.json \
	--k $(K) \
	--max_context_length $(MAX_CONTEXT_LENGTH)
	./$(MOULINETTE) evaluate_student_search_results \
	$(SEARCH_RESULTS_DIR)/dataset_docs_public.json \
	$(DATASET_DIR)/AnsweredQuestions/dataset_docs_public.json \
	--k $(K) \
	--max_context_length $(MAX_CONTEXT_LENGTH)

evo: prepare-datasets index run-search_dataset_code run-search_dataset_docs run-moulinette

test:
	uv run pytest

lint:
	uv run flake8 . --exclude=.venv,data,data/downloads,tests
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs --exclude='(^|/)(\.venv|data|data/downloads|tests)(/|$$)'

clean:
	find . -name '__pycache__' -exec rm -rf {} +
	find . -name '.pytest_cache' -exec rm -rf {} +
	find . -name '.mypy_cache' -exec rm -rf {} +


.PHONY: help uv install run debug prepare-datasets prepare-moulinette prepare-vllm index search evaluate run-search_dataset_code run-search_dataset_docs run-answer run-answer-dataset_code run-answer-dataset_docs run-moulinette evo test lint clean