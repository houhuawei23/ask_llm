"""Per-file text/markdown translation collaborator (P4.5).

Owns the read → split → build tasks → checkpointed translate → export flow
for a single text or markdown file. Split out of ``TranslationService``,
which is now an immutable-ish aggregator delegating per-file work here.

Thread-safety: instances carry only immutable run configuration (provider,
model, pricing, app config). Per-run results are returned to the caller
(inside ``TranslationJobResult.results``) instead of being accumulated into
shared mutable state, so files can be processed concurrently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from ask_llm.batch.command_runner import compute_checkpoint_digest, run_with_checkpoint
from ask_llm.config.manager import ConfigManager
from ask_llm.core.binary_splitter import create_markdown_splitter
from ask_llm.core.text_splitter import TextChunk, detect_file_type
from ask_llm.engine.task_models import (
    BatchResult,
    BatchTask,
    ModelConfig,
    TaskStatus,
    sum_result_tokens,
)
from ask_llm.translation.chunk_balance import (
    plain_text_chunks_by_tokens,
    rebalance_translation_chunks,
)
from ask_llm.translation.exporter import TranslationExporter
from ask_llm.translation.options import (
    TranslationJobResult,
    TranslationOptions,
    failed_job_result,
    report_file_failure,
)
from ask_llm.translation.path_resolver import resolve_translation_output_path
from ask_llm.translation.structure_check import (
    structure_losses,
    validate_result_structure,
)
from ask_llm.translation.translator import Translator
from ask_llm.utils.console import console
from ask_llm.utils.file_handler import FileHandler
from ask_llm.utils.pricing import PricingMap, format_cost_estimate
from ask_llm.utils.token_counter import TokenCounter


@dataclass
class TextTranslationJob:
    """Container for a prepared text/markdown translation job."""

    file_path: str
    file_type: str
    chunks: list[TextChunk]
    tasks: list[BatchTask]
    output_path: str
    # Full source text the chunk spans refer to; enables lossless,
    # position-aware reassembly at export time.
    original_text: str = ""


class TextFileTranslator:
    """Translate a single text/markdown file end to end."""

    def __init__(
        self,
        config_manager: ConfigManager,
        *,
        provider: str,
        model: str,
        pricing_map: PricingMap | None = None,
        pricing_source: Path | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.provider = provider
        self.model = model
        self.pricing_map = pricing_map or {}
        self.pricing_source = pricing_source

    def prepare(
        self,
        file_path: str,
        options: TranslationOptions,
        *,
        output: str | None,
        output_is_dir: bool,
        effective_suffix: str,
        glossary_pairs: list[tuple[str, str]],
        stream: bool,
    ) -> TextTranslationJob | None:
        """Read, split, and build translation tasks for a text/markdown file."""
        console.print()
        console.print(f"[bold]Preparing: {file_path}[/bold]")

        file_type = detect_file_type(file_path)
        if file_type not in ("markdown", "text"):
            console.print_warning(
                f"Unsupported file type: {Path(file_path).suffix}. "
                f"Only .txt, .md, and .ipynb files are supported. Skipping."
            )
            return None

        try:
            content = FileHandler.read(file_path, show_progress=not stream)
        except Exception as e:
            console.print_error(f"Failed to read file {file_path}: {e}")
            return None

        if not content.strip():
            console.print_warning(f"File {file_path} is empty. Skipping.")
            return None

        # Build the translator first so its prompt template can size the chunk
        # budget (D2): reserving the prompt tokens keeps a large translation
        # template + near-full window from overflowing.
        translator = Translator(
            target_language=options.target_language,
            source_language=options.source_language,
            style=options.style,
            custom_prompt_template=None,
            prompt_file=options.prompt_file,
            glossary_pairs=glossary_pairs,
        )
        prompt_overhead = TokenCounter.count_tokens(
            translator.prompt_template_for_batch(), self.model
        )

        if file_type == "markdown":
            chunks = create_markdown_splitter(
                self.model, options.max_chunk_tokens, prompt_overhead_tokens=prompt_overhead
            ).split(content)
        else:
            chunks = plain_text_chunks_by_tokens(
                content, self.model, options.max_chunk_tokens, prompt_overhead
            )

        if not chunks:
            console.print_warning(f"No chunks created from {file_path}. Skipping.")
            return None

        n_before = len(chunks)
        chunks = rebalance_translation_chunks(
            chunks,
            self.model,
            max_chunk_tokens=options.max_chunk_tokens,
            enabled=options.balance_translation_chunks,
            prompt_overhead=prompt_overhead,
        )
        if len(chunks) != n_before:
            console.print_info(
                f"Token rebalance: {n_before} -> {len(chunks)} chunk(s) "
                f"(cap ≈ {options.max_chunk_tokens} tokens)"
            )
        else:
            console.print_info(f"Split into {len(chunks)} chunk(s)")

        model_config = ModelConfig(
            provider=self.provider,
            model=self.model,
            temperature=options.temperature,
            max_tokens=options.max_output_tokens,
        )

        tasks = translator.create_translation_tasks(chunks, model_config)
        output_path = self.resolve_output_path(
            file_path, output=output, output_is_dir=output_is_dir, suffix=effective_suffix
        )

        return TextTranslationJob(
            file_path=file_path,
            file_type=file_type,
            chunks=chunks,
            tasks=tasks,
            output_path=output_path,
            original_text=content,
        )

    @staticmethod
    def resolve_output_path(
        file_path: str,
        *,
        output: str | None,
        output_is_dir: bool,
        suffix: str,
    ) -> str:
        """Resolve the output path for a text/markdown translation."""
        return resolve_translation_output_path(file_path, output, output_is_dir, suffix=suffix)

    @staticmethod
    def checkpoint_path(output_path: str) -> str:
        """Return the default checkpoint path for a translation output file."""
        return f"{output_path}.trans_checkpoint.json"

    def translate_and_export(
        self,
        job: TextTranslationJob,
        options: TranslationOptions,
        *,
        force: bool,
        stream: bool,
        stream_api: bool,
    ) -> TranslationJobResult:
        """Translate and export a single text/markdown file."""
        console.print()
        console.print(f"[bold]Translating: {job.file_path}[/bold]")

        # M9: refuse before spending API tokens — the only remaining existence
        # check used to live in export_text_file, after the whole run finished.
        # Resume runs are exempt: they legitimately append to prior progress.
        output_file = Path(job.output_path)
        if output_file.exists() and not force and not options.resume:
            raise FileExistsError(
                f"Output file already exists: {job.output_path}. Use --force to overwrite."
            )

        checkpoint_path = self.checkpoint_path(job.output_path)

        # Shared checkpoint lifecycle (P4.1). Canonical drift resolution:
        # early-return with all chunks previously completed now KEEPS the
        # checkpoint (batch behavior) instead of unlinking it.
        try:
            outcome = run_with_checkpoint(
                command="trans",
                config_digest=compute_checkpoint_digest(job.file_path, job.tasks),
                checkpoint_path=checkpoint_path,
                tasks=job.tasks,
                config_manager=self.config_manager,
                resume=bool(options.resume and Path(checkpoint_path).exists()),
                max_retries=options.retries,
                max_workers=options.threads,
                show_progress=not stream,
                clamp_workers_to_task_count=True,
                stream_api=stream_api,
                # Reject structurally incomplete translations *before* the
                # checkpoint records them as SUCCESS (or --resume skips them).
                validate_result=validate_result_structure,
            )
        except Exception as e:
            return report_file_failure(job.file_path, e, job.output_path)

        if outcome.all_previously_completed:
            console.print_info("All chunks already translated according to checkpoint.")
            results = sorted(outcome.results, key=lambda r: r.task_id)
            job_result = self.export_text_file(
                job,
                results,
                options.preserve_format,
                options.include_original,
                force=force,
                resume=bool(options.resume),
                retries=0,
                structure_rejected=set(outcome.structure_rejected),
            )
            job_result.results = results
            return job_result

        processor = outcome.processor
        results = sorted(outcome.results, key=lambda r: r.task_id)

        failed_count = sum(1 for r in results if r.status == TaskStatus.FAILED)
        successful_chunks = sum(1 for r in results if r.status == TaskStatus.SUCCESS)
        if (
            successful_chunks == 0
            and failed_count > 0
            and getattr(processor, "auth_error_logged", False)
        ):
            console.print_error(f"翻译失败: API 认证错误, {job.file_path} 未产生有效译文。")
            return failed_job_result(
                job.file_path, job.output_path, "API authentication error", results=results
            )

        metrics = getattr(processor, "last_metrics", None)
        retry_count = metrics.retried if metrics is not None else 0

        if outcome.interrupted:
            console.print_warning(f"翻译中断: 已保存进度到 {checkpoint_path}，使用 --resume 继续。")
        elif failed_count > 0:
            # Checkpoint is guaranteed present here (run_with_checkpoint only
            # unlinks on a zero-failure run), so --resume re-runs just these.
            console.print_warning(
                f"部分分块失败({failed_count} 个): 进度已保存到 {checkpoint_path}，"
                f"使用 --resume 可只重试失败分块；频繁 503/限流时可调高 translation.retries。"
            )

        job_result = self.export_text_file(
            job,
            results,
            options.preserve_format,
            options.include_original,
            force=force,
            resume=bool(options.resume),
            retries=retry_count,
            structure_rejected=set(outcome.structure_rejected),
        )
        job_result.results = results
        return job_result

    def export_text_file(
        self,
        job: TextTranslationJob,
        results: list[BatchResult],
        preserve_format: bool,
        include_original: bool,
        *,
        force: bool,
        resume: bool = False,
        retries: int = 0,
        structure_rejected: set[int] | None = None,
    ) -> TranslationJobResult:
        """Export translated chunks for a single text/markdown file.

        ``structure_rejected`` carries task ids rejected by the pre-checkpoint
        validator: those results are FAILED (so already excluded from the
        second gate) but must still be reported as a *partial* translation.
        """
        failed_count = sum(1 for r in results if r.status == TaskStatus.FAILED)
        successful_chunks = sum(1 for r in results if r.status == TaskStatus.SUCCESS)
        # Second gate (the first runs before checkpoint.merge in
        # run_with_checkpoint): catches structurally incomplete results on
        # resumed/all-previously-completed runs and for direct exporters.
        rejected = structure_rejected or set()
        incomplete_count = len(structure_losses(results)) + sum(
            1 for r in results if r.task_id in rejected
        )

        # Audit 2.8: totals reflect ALL attempts (what the user actually paid,
        # matching ExecutionReport) — not just successful chunks.
        total_in, total_out = sum_result_tokens(results)

        if failed_count > 0:
            console.print_warning(f"{failed_count} chunk(s) failed to translate")
        if incomplete_count > 0:
            console.print_warning(
                f"{incomplete_count} chunk(s) lost headings/math/image links "
                f"(original text kept for those chunks)"
            )
        if successful_chunks == 0 and failed_count > 0 and incomplete_count == 0:
            console.print_error(f"翻译失败: {job.file_path} 所有分块均失败。")
            result = failed_job_result(job.file_path, job.output_path, "All chunks failed")
            result.input_tokens = total_in
            result.output_tokens = total_out
            return result
        # When every chunk was rejected for structural loss there is still a
        # useful export (originals kept), so fall through to the partial path.

        exporter = TranslationExporter(
            chunks=job.chunks,
            results=results,
            preserve_format=preserve_format,
            include_original=include_original,
            original_text=job.original_text or None,
        )

        output_ext = Path(job.output_path).suffix.lower()
        output_format = None
        if output_ext == ".json":
            output_format = "json"
        elif output_ext in (".md", ".markdown"):
            output_format = "markdown"

        try:
            output_file = Path(job.output_path)
            # H1/2.25: a resumed run legitimately overwrites the prior (partial)
            # export — the pre-spend check already exempts resume, and the export
            # gate must too, or the run pays to finish chunks and then dies here.
            if output_file.exists() and not force and not resume:
                raise FileExistsError(
                    f"Output file already exists: {job.output_path}. Use --force to overwrite."
                )

            exported_path = exporter.export(job.output_path, format_type=output_format)
            console.print_success(f"Translation saved to: {exported_path}")

            console.print(f"  Successful: {successful_chunks}/{len(results)}")
            if failed_count > 0:
                console.print_warning(f"  Failed: {failed_count}/{len(results)}")
                if resume:
                    console.print_info(
                        "Resumed export with failed chunks (originals kept for failed "
                        "chunks). Re-run with --resume after fixing the provider to "
                        "retry only the failures."
                    )

            # total_in/total_out were already computed above (Audit 2.8, all attempts)
            console.print(
                format_cost_estimate(
                    self.provider,
                    self.model,
                    total_in,
                    total_out,
                    self.pricing_map,
                    pricing_source=self.pricing_source,
                )
            )
            # Audit 2.2: any failed chunk OR any structural loss is no longer a
            # clean success — the file exports (bad chunks keep original text)
            # but counts as partial, so the CLI exits non-zero.
            problems: list[str] = []
            if failed_count:
                problems.append(f"{failed_count} chunk(s) failed")
            if incomplete_count:
                problems.append(f"{incomplete_count} chunk(s) with structural loss")
            return TranslationJobResult(
                file_path=job.file_path,
                output_path=str(exported_path),
                input_tokens=total_in,
                output_tokens=total_out,
                success=not problems,
                error="; ".join(problems) if problems else None,
                retries=retries,
                partial=bool(problems),
            )

        except FileExistsError:
            console.print_error(
                f"Output file already exists: {job.output_path}. Use --force to overwrite."
            )
            return failed_job_result(job.file_path, job.output_path, "Output file already exists")
        except Exception as e:
            console.print_error(f"Failed to export translation: {e}")
            logger.exception("Export error")
            return failed_job_result(job.file_path, job.output_path, str(e))
