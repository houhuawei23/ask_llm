"""Shared translation option/result dataclasses (P4.5).

Home of the value types used by ``TranslationService`` and its per-file
collaborators (``TextFileTranslator`` / ``NotebookFileTranslator``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loguru import logger

from ask_llm.engine.task_models import BatchResult
from ask_llm.batch.execution_report import ExecutionReport
from ask_llm.utils.console import console


@dataclass
class TranslationOptions:
    """Resolved translation options used by TranslationService."""

    target_language: str
    source_language: str
    style: str
    threads: int
    max_parallel_files: int
    retries: int
    balance_translation_chunks: bool
    max_chunk_tokens: int
    max_output_tokens: int
    preserve_format: bool
    include_original: bool
    temperature: float | None
    translatable_extensions: list[str]
    recursive_dir: bool
    prompt_file: str | None = None
    resume: bool = False


@dataclass
class TranslationJobResult:
    """Result of translating a single input file.

    ``results`` carries the per-chunk ``BatchResult`` list for session-report
    aggregation (P4.5: results travel with the job result instead of being
    accumulated into shared mutable state from worker threads).
    """

    file_path: str
    output_path: str | None
    input_tokens: int
    output_tokens: int
    success: bool
    error: str | None = None
    retries: int = 0
    results: list[BatchResult] = field(default_factory=list)
    # Audit 2.2: exported despite some failed chunks (which fall back to the
    # original text). ``success`` is False in that case so scripts see a
    # non-zero exit; ``partial`` distinguishes it from a total failure.
    partial: bool = False


def failed_job_result(
    file_path: str,
    output_path: str | None,
    error: str,
    *,
    results: list[BatchResult] | None = None,
) -> TranslationJobResult:
    """Failed single-file result with zero usage (shared failure shape)."""
    return TranslationJobResult(
        file_path=file_path,
        output_path=output_path,
        input_tokens=0,
        output_tokens=0,
        success=False,
        error=error,
        results=results or [],
    )


def report_file_failure(
    file_path: str,
    error: Exception,
    output_path: str | None = None,
) -> TranslationJobResult:
    """Surface one file's translation failure and wrap it (shared except-body)."""
    console.print_error(f"Failed to translate {file_path}: {error}")
    logger.exception("Translation error")
    return failed_job_result(file_path, output_path, str(error))


@dataclass
class TranslationSessionResult:
    """Aggregate result of a full translation session."""

    job_results: list[TranslationJobResult] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    successful_files: int = 0
    failed_files: int = 0
    # Audit 2.2: files exported with some failed chunks. Counted into
    # ``failed_files`` too, so CLIs exit non-zero on partial translations.
    partial_files: int = 0
    total_retries: int = 0
    report: ExecutionReport | None = None
