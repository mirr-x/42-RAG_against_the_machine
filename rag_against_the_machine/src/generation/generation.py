""" Generation module for the RAG system. """

import sys
import uuid
from typing import Any
from pathlib import Path


import json
from tqdm import tqdm
from pydantic import ValidationError

from src.models import (
    Chunk,
    CodeChunk,
    MarkdownChunk,
    MinimalAnswer,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.generation.llm import (
    LLM,
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
)
from src.retrieval import Retriever


class Generation:
    """Class for generating responses in the RAG system."""

    def __init__(self, llm: LLM) -> None:
        """
        Initialize the Generation class with a model.

        Args:
            llm: The LLM used for generating responses.
        """
        self.llm = llm

    @staticmethod
    def format_chunks_for_llm_as_xml(chunks: list[Chunk]) -> str:
        """Format retrieved chunks as XML documents for the language model.

        Args:
            chunks: The chunks to serialize, including their metadata.

        Returns:
            A string containing one XML document block per chunk.
        """
        formatted_blocks = []

        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.metadata
            # Build specific attributes based on the metadata type
            if isinstance(meta, CodeChunk):
                header_info = (
                    f'type="code" file="{chunk.file_path}" '
                    f'symbol="{meta.name}" kind="{meta.type}" '
                    f'parent="{meta.parent_context or "None"}" '
                    f'lines="{meta.start_line}-{meta.end_line}"'
                )
            elif isinstance(meta, MarkdownChunk):
                header_info = (
                    f'type="markdown" file="{chunk.file_path}" '
                    f'section="{meta.title}" '
                    f'lines="{meta.start_line}-{meta.end_line}"'
                )
            else:
                header_info = f'file="{chunk.file_path}"'

            # Wrap in XML tags
            block = (
                f"<document index=\"{i}\" {header_info}>\n"
                f"{chunk.content}\n</document>"
            )
            formatted_blocks.append(block)

        return "\n\n".join(formatted_blocks)

    def generate(
        self,
        question: str,
        retrieved_sources: list[Chunk],
        question_id: str | None = None,
    ) -> MinimalAnswer:
        """Generate a structured, source-linked answer for one question."""
        selected_sources = list(retrieved_sources)
        # with open('soursssss', 'w') as f:
        #     # save contents of selected_sources to file for debugging
        #     for source in selected_sources:
        #         f.write(f"File: {source.file_path}\n")
        #         f.write(f"Content: {source.content}\n")
        #         f.write(f"Metadata: {source.metadata}\n\n")
        #         f.write(f"======================================================\n")
        while True:
            contexts = self.format_chunks_for_llm_as_xml(selected_sources)
            prompt = self.llm.build_qwen_prompt(question, contexts)
            # with open("debug_prompt.txt", "w", encoding="utf-8") as f:
            #     f.write(prompt)
            prompt_tokens = self.llm.tokenizer.encode(
                prompt,
                add_special_tokens=False,
            )
            if (
                len(prompt_tokens) + MAX_NEW_TOKENS
                <= MAX_CONTEXT_TOKENS
            ):
                break
            if not selected_sources:
                raise ValueError(
                    "The question and system prompt exceed the model's "
                    "context limit."
                )
            selected_sources.pop()

        print(
            "Generating the answer on CPU; this may take a few minutes...",
            file=sys.stderr,
            flush=True,
        )
        generated: Any = self.llm.pipeline(
            prompt,
            return_full_text=False,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
        if (
            not isinstance(generated, list)
            or not generated
            or not isinstance(generated[0], dict)
            or not isinstance(generated[0].get("generated_text"), str)
        ):
            raise RuntimeError(
                "The language model returned an invalid response."
            )

        answer = generated[0]["generated_text"]
        cleaned_answer = self.clean_generated_answer(answer)

        return MinimalAnswer(
            question_id=(
                question_id if question_id is not None else str(uuid.uuid4())
            ),
            question=question,
            retrieved_sources=[
                MinimalSource(
                    file_path=source.file_path,
                    first_character_index=source.first_character_index,
                    last_character_index=source.last_character_index,
                )
                for source in selected_sources
            ],
            answer=cleaned_answer,
        )

    @staticmethod
    def clean_generated_answer(answer: str) -> str:
        """Remove whitespace and contradictory unavailable suffixes."""
        unavailable = (
            "I cannot find the answer in the provided sources."
        )
        cleaned = answer.strip()
        if cleaned.endswith(unavailable):
            before = cleaned[: -len(unavailable)].strip(" \n\t-:")
            if before:
                cleaned = before
            else:
                cleaned = unavailable
        return cleaned

    def generate_batch(
        self,
        dataset_path: Path,
        save_directory: Path,
        retriever: Retriever,
        k: int | None = None,
    ) -> Path:
        """Answer a student search-results file and save structured output."""
        if not dataset_path.exists():
            raise FileNotFoundError("Dataset file not found.")
        if k is not None and k <= 0:
            raise ValueError("k must be a positive integer.")

        try:
            save_directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ValueError(
                f"Error creating saved directory: {error}"
            ) from error

        # Load retrieval results
        try:
            with dataset_path.open('r', encoding='utf-8') as file:
                search_results = StudentSearchResults.model_validate(
                    json.load(file)
                )
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValidationError,
        ) as error:
            raise ValueError(
                f"Error loading or validating dataset file: {error}"
            ) from error

        if search_results.k <= 0:
            raise ValueError(
                "Search results must declare a positive k value."
            )
        output_k = search_results.k
        if k is not None:
            output_k = min(k, search_results.k)  # delete me using agent

        results: list[MinimalAnswer] = []
        for question in tqdm(
            search_results.search_results,
            desc="Generating answers",
            unit=" question",
        ):
            source_references = question.retrieved_sources[:output_k]
            retrieved_sources = retriever.resolve_sources(source_references)
            results.append(self.generate(
                question=question.question,
                retrieved_sources=retrieved_sources,
                question_id=question.question_id,
            ))
        try:
            output = StudentSearchResultsAndAnswer(
                search_results=results,
                k=output_k,
            )
            output_file_path = save_directory / dataset_path.name
            with output_file_path.open('w', encoding='utf-8') as f:
                json.dump(output.model_dump(), f, ensure_ascii=False, indent=4)
        except (OSError, TypeError, ValueError) as e:
            raise ValueError(f"Error saving generated answers: {e}") from e
        return output_file_path
