"""Single-config task execution for the batch pipeline (P1.3 / TaskExecutor).

Owns, for one provider/model attempt: rate-limit acquire, adapter lookup,
streaming collection (via :func:`stream_and_collect`), request metadata
construction, progress updates, and the auth-error log de-duplication.

Extracted from ``GlobalBatchProcessor`` (ARCHITECTURE_REVIEW.md §7.2 / P1.3) so
execution is separable from scheduling and retry orchestration. The two
module-level helpers moved with it because they are consumed only here
(``_update_global_task_progress_failed``) or by both here and the provider cache
(``paper_request_timeout_seconds``); keeping them in this module avoids a
circular import with ``batch_processor``.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping

from rich.progress import Progress, TaskID

from ask_llm.config.context import get_config_or_none
from ask_llm.engine.task_models import BatchResult, BatchTask, ModelConfig, TaskStatus
from ask_llm.engine.error_keywords import (
    ErrorCategory,
    classify_error_message,
    is_retryable_error,
)
from ask_llm.core.models import RequestMetadata
from ask_llm.engine.processor import RequestProcessor
from ask_llm.core.protocols import LLMProviderProtocol
from ask_llm.engine.stream_collector import stream_and_collect
from ask_llm.engine.telemetry import LogContext, bind_context
from ask_llm.utils.preflight import shorten_message
from ask_llm.utils.rate_limiter import GlobalRateLimiter, get_global_rate_limiter
from ask_llm.utils.token_counter import TokenCounter

# One-line failure reason bound for progress-bar labels.
_FAILED_REASON_CHARS = 40


def paper_request_timeout_seconds() -> float:
    """Paper explain HTTP timeout from unified config, default 600s.

    Shared by provider-cache construction and task execution.
    """
    lr = get_config_or_none()
    if lr is None:
        return 600.0
    return float(lr.unified_config.paper.request_timeout_seconds)


def _require_nonempty_response(response: str) -> None:
    """Refuse to reward an empty completion with SUCCESS.

    A model that streams nothing (reasoning exhausting ``max_tokens`` before
    any content, truncation, provider hiccup) used to be recorded as a
    successful task and merged into the checkpoint — ``--resume`` then skipped
    the chunk forever and the export silently kept the original text. Raising
    routes the attempt through the standard failure/retry path (the message
    matches the transient ``empty response`` keyword rule).
    """
    if not (response or "").strip():
        raise RuntimeError(
            "Empty response from model: no content was returned "
            "(commonly reasoning-token exhaustion or output truncation)"
        )


class RateLimitAcquireTimeoutError(RuntimeError):
    """Acquiring a rate-limit token timed out (audit 3.3).

    Distinct type so the executor can flag the result ``throttled``: the
    runner tail-requeues the task (budget untouched) instead of classifying it
    as a transient API error and re-blocking a worker on every retry.
    """


def _update_global_task_progress_failed(
    progress: Progress | None,
    progress_task_id: TaskID | None,
    model_key: str,
    task_id: int,
    progress_tokens: str,
    *,
    retry_count: int,
    max_retries: int,
    error_msg: str,
    category: ErrorCategory,
) -> None:
    """Mark a global task as failed in the progress bar (no-op if no progress).

    A failure that still has retry budget and is retryable under the same
    :func:`is_retryable_error` gate the runner uses is labeled retry-pending
    (``↻ 第k/N次失败, 将重试``) rather than a dead ``✗ Failed`` — during the
    backoff window the old label made a healthy retry loop look like the run
    had died. The predicate MUST mirror the runner's actual gate (keyword
    match on the message, not the error category): a billing/model-error
    failure is retryable in category yet never retried, and promising a
    retry the runner will not make is the exact misleading-label bug this
    helper exists to prevent.
    """
    if not (progress and progress_task_id is not None):
        return
    reason = shorten_message(error_msg or category.value, max_chars=_FAILED_REASON_CHARS)
    retry_pending = retry_count < max_retries and is_retryable_error(error_msg or "")
    if retry_pending:
        description = (
            f"{model_key} Task {task_id} ({progress_tokens} tokens): "
            f"↻ 第{retry_count + 1}/{max_retries + 1}次失败, 将重试: {reason}"
        )
    else:
        description = f"{model_key} Task {task_id} ({progress_tokens} tokens): ✗ Failed: {reason}"
    progress.update(progress_task_id, description=description, completed=100)


class TaskExecutor:
    """Execute a single provider/model attempt for a batch task."""

    def __init__(
        self,
        *,
        verbose: bool = False,
        stream_api: bool = True,
        rate_limiter: GlobalRateLimiter | None = None,
        max_retries: int = 3,
    ) -> None:
        self.verbose = verbose
        self.stream_api = stream_api
        # Explicit injection (P0): the executor used to call
        # get_global_rate_limiter() bare, silently depending on
        # GlobalBatchProcessor configuring the singleton first. Whatever runs
        # this executor must hand it the configured limiter.
        self.rate_limiter = rate_limiter
        # Retry budget mirrored from the runner so progress labels can tell a
        # pending retry from a terminal failure (2.25).
        self.max_retries = max(0, max_retries)
        self._auth_error_lock = threading.Lock()
        # M3: dedupe per provider/model — a single executor-level flag let the
        # first failing provider silence every *other* provider's auth errors.
        self._auth_error_logged_keys: set[str] = set()

    def _get_limiter(self) -> GlobalRateLimiter:
        """Return the injected limiter, falling back to the process singleton."""
        if self.rate_limiter is not None:
            return self.rate_limiter
        return get_global_rate_limiter()

    @property
    def auth_error_logged(self) -> bool:
        """True once any provider's auth failure has been logged (flag view)."""
        return bool(self._auth_error_logged_keys)

    def log_task_failure(
        self,
        task_id: int,
        model_key: str,
        error_msg: str,
        category: ErrorCategory | None = None,
    ) -> None:
        """Log task failure; collapse duplicate authentication errors from parallel workers."""
        if category is None:
            category = classify_error_message(error_msg)
        ctx = LogContext(task_id=task_id, phase="global_batch")
        bound = bind_context(ctx).bind(model_key=model_key, error_category=category.value)
        if category == ErrorCategory.AUTHENTICATION:
            with self._auth_error_lock:
                if model_key not in self._auth_error_logged_keys:
                    self._auth_error_logged_keys.add(model_key)
                    bound.error(
                        f"API authentication failed ({model_key}): {error_msg}\n"
                        "(Further parallel tasks with the same auth error are logged at DEBUG only.)"
                    )
                else:
                    bound.debug(f"Task failed (auth): {error_msg}")
        else:
            bound.error(f"Task failed ({model_key}): {error_msg}")

    @staticmethod
    def _attempt_context(
        task: BatchTask, model_config: ModelConfig, result: BatchResult
    ) -> LogContext:
        """Correlation context shared by both task kinds."""
        return LogContext(
            task_id=task.task_id,
            provider=model_config.provider,
            model=model_config.model,
            attempt=result.retry_count + 1,
            phase="global_batch",
        )

    @staticmethod
    def _verbose_api_params(model_config: ModelConfig, *extra: str) -> str:
        """Verbose API-call log line shared by both task kinds."""
        parts = [
            f"provider={model_config.provider}",
            f"model={model_config.model}",
        ]
        if model_config.temperature is not None:
            parts.append(f"temperature={model_config.temperature}")
        if model_config.max_tokens is not None:
            parts.append(f"max_tokens={model_config.max_tokens}")
        parts.extend(extra)
        return ", ".join(parts)

    @staticmethod
    def _success_metadata(
        provider: LLMProviderProtocol,
        model_config: ModelConfig,
        input_stats: dict,
        *,
        output_words: int,
        output_tokens: int,
        latency: float,
    ) -> RequestMetadata:
        """Finalize a successful attempt's RequestMetadata."""
        return RequestMetadata.from_execution(
            provider_name=provider.name,
            model=model_config.model,
            temperature=model_config.temperature,
            default_temperature=provider.config.api_temperature,
            input_stats=input_stats,
            output_words=output_words,
            output_tokens=output_tokens,
            latency=latency,
        )

    def _run_paper_explain(
        self,
        task: BatchTask,
        model_config: ModelConfig,
        model_key: str,
        processor: RequestProcessor,
        provider: LLMProviderProtocol,
        paper_timeout: float | None,
        progress: Progress | None,
        progress_task_id: TaskID | None,
        input_tokens: int | None,
        result: BatchResult,
    ) -> tuple[BatchResult, str]:
        """Paper explain: streaming completion + live output token estimate (same UX as trans)."""
        input_stats = TokenCounter.estimate_tokens(task.prompt.strip(), model_config.model)
        input_token_count = input_stats["token_count"]
        display_input_tokens = input_tokens if input_tokens is not None else input_token_count
        progress_tokens = f"paper≈{display_input_tokens} tok"

        if progress and progress_task_id is not None:
            attempt_note = f"(第{result.retry_count + 1}次尝试)" if result.retry_count > 0 else ""
            progress.update(
                progress_task_id,
                description=(
                    f"{model_key} paper task {task.task_id} ({progress_tokens} tokens): "
                    f"0 out{attempt_note}"
                ),
            )

        ctx = self._attempt_context(task, model_config, result)

        if self.verbose:
            bind_context(ctx).info(
                "Paper API: "
                + self._verbose_api_params(
                    model_config,
                    f"input_tokens={display_input_tokens}",
                    f"timeout={paper_timeout}s",
                )
            )

        stream_iter = processor.iter_process_raw_stream(
            task.prompt,
            temperature=model_config.temperature,
            model=model_config.model,
            max_tokens=model_config.max_tokens,
            return_reasoning=task.return_reasoning,
        )
        description_prefix = f"{model_key} paper task {task.task_id} ({progress_tokens} tokens)"
        response, reasoning_out, _output_token_count, latency = stream_and_collect(
            stream_iter,
            model_config,
            progress,
            progress_task_id,
            description_prefix,
            return_reasoning=task.return_reasoning,
        )
        _require_nonempty_response(response)

        out_for_count = response
        if reasoning_out:
            out_for_count = f"{reasoning_out}\n{response}"
        output_stats = TokenCounter.estimate_tokens(out_for_count, model_config.model)

        metadata = self._success_metadata(
            provider,
            model_config,
            input_stats,
            output_words=output_stats["word_count"],
            output_tokens=output_stats["token_count"],
            latency=latency,
        )

        result.response = response
        result.reasoning = reasoning_out
        result.metadata = metadata
        result.status = TaskStatus.SUCCESS

        if progress and progress_task_id is not None:
            ot = metadata.output_tokens
            progress.update(
                progress_task_id,
                description=(f"{model_key} paper task {task.task_id}: ✓ Complete ({ot} out)"),
                completed=100,
            )

        bind_context(ctx).debug("Paper job completed")
        return result, progress_tokens

    def _run_translation_chunk(
        self,
        task: BatchTask,
        model_config: ModelConfig,
        model_key: str,
        processor: RequestProcessor,
        provider: LLMProviderProtocol,
        progress: Progress | None,
        progress_task_id: TaskID | None,
        input_tokens: int | None,
        result: BatchResult,
        body_tokens: int,
    ) -> tuple[BatchResult, str]:
        """Translation chunk: format prompt + stream via RequestProcessor.process."""
        full_prompt = processor.format_prompt(task.content, task.prompt)

        input_stats = TokenCounter.estimate_tokens(full_prompt, model_config.model)
        input_token_count = input_stats["token_count"]
        display_input_tokens = input_tokens if input_tokens is not None else input_token_count
        progress_tokens = f"body≈{body_tokens} input≈{display_input_tokens}"

        ctx = self._attempt_context(task, model_config, result)

        if self.verbose:
            extra = [f"top_p={model_config.top_p}"] if model_config.top_p is not None else []
            bind_context(ctx).info(
                "API Call: "
                + self._verbose_api_params(
                    model_config, *extra, f"input_tokens={display_input_tokens}"
                )
            )

        if progress and progress_task_id is not None:
            attempt_note = f"(第{result.retry_count + 1}次尝试)" if result.retry_count > 0 else ""
            progress.update(
                progress_task_id,
                description=(
                    f"{model_key} Task {task.task_id} ({progress_tokens} tokens): "
                    f"Processing...{attempt_note}"
                ),
            )
        elif progress is None:
            bind_context(ctx).info(f"Translation chunk start ({model_key}, {progress_tokens})")

        stream_iter = processor.process(
            content=task.content,
            prompt_template=task.prompt,
            temperature=model_config.temperature,
            model=model_config.model,
            max_tokens=model_config.max_tokens,
            stream=self.stream_api,
        )
        description_prefix = f"{model_key} Task {task.task_id} ({progress_tokens} tokens)"
        response, _, output_token_count, latency = stream_and_collect(
            stream_iter,
            model_config,
            progress,
            progress_task_id,
            description_prefix,
            return_reasoning=False,
        )
        _require_nonempty_response(response)

        metadata = self._success_metadata(
            provider,
            model_config,
            input_stats,
            output_words=TokenCounter.count_words(response),
            output_tokens=output_token_count,
            latency=latency,
        )

        result.response = response
        result.metadata = metadata
        result.status = TaskStatus.SUCCESS

        if self.verbose:
            bind_context(ctx).info(
                f"API Call Completed: "
                f"output_tokens={output_token_count}, "
                f"latency={latency:.2f}s, "
                f"status=success"
            )

        if progress and progress_task_id is not None:
            progress.update(
                progress_task_id,
                description=f"{model_key} Task {task.task_id} ({progress_tokens} tokens): ✓ Complete ({output_token_count} out)",
                completed=100,
            )
        elif progress is None:
            bind_context(ctx).info(
                f"Translation chunk complete ({output_token_count} output tokens)"
            )

        bind_context(ctx).debug("Task completed successfully")
        return result, progress_tokens

    def try_run_with_config(
        self,
        task: BatchTask,
        model_config: ModelConfig,
        provider_cache: Mapping[str, LLMProviderProtocol],
        retry_count: int,
        progress: Progress | None,
        progress_task_id: TaskID | None,
        input_tokens: int | None,
    ) -> BatchResult:
        """Attempt to process a task with a single provider/model config.

        Returns a ``BatchResult`` (success or failure) without raising.
        """
        model_key = model_config.model_key
        display_input_tokens = input_tokens if input_tokens is not None else 0

        result = BatchResult(
            task_id=task.task_id,
            prompt=task.prompt,
            content=task.content,
            output_filename=task.output_filename,
            model_settings=model_config,
            status=TaskStatus.PROCESSING,
            retry_count=retry_count,
        )
        ctx = LogContext(
            task_id=task.task_id,
            provider=model_config.provider,
            model=model_config.model,
            attempt=retry_count + 1,
            phase="global_batch",
        )
        body_tokens = TokenCounter.count_tokens(task.content, model_config.model)
        progress_tokens = f"body≈{body_tokens} input≈{display_input_tokens}"

        try:
            limiter = self._get_limiter()
            acquire_timeout = limiter.acquire_timeout(model_config.provider, model_config.model)
            acquired = limiter.acquire(
                model_config.provider,
                model_config.model,
                timeout=acquire_timeout,
            )
            if not acquired:
                raise RateLimitAcquireTimeoutError(
                    f"Rate limit wait timeout for {model_config.provider}/{model_config.model} "
                    f"after {acquire_timeout:.0f}s (configure "
                    f"rate_limits.<provider>.acquire_timeout_seconds to raise it)"
                )

            paper_timeout: float | None = None
            if task.task_kind == "paper_explain":
                paper_timeout = paper_request_timeout_seconds()

            cache_key = model_key
            if task.task_kind == "paper_explain":
                cache_key += f" / timeout={paper_timeout}"
            provider = provider_cache.get(cache_key)
            if provider is None:
                raise ValueError(f"Provider not found in cache for {cache_key}")
            processor = RequestProcessor(provider)

            if task.task_kind == "paper_explain":
                result, _ = self._run_paper_explain(
                    task,
                    model_config,
                    model_key,
                    processor,
                    provider,
                    paper_timeout,
                    progress,
                    progress_task_id,
                    input_tokens,
                    result,
                )
            else:
                result, _ = self._run_translation_chunk(
                    task,
                    model_config,
                    model_key,
                    processor,
                    provider,
                    progress,
                    progress_task_id,
                    input_tokens,
                    result,
                    body_tokens,
                )
            return result

        except RateLimitAcquireTimeoutError as e:
            # Audit 3.3: throttle wait exhaustion is its own outcome — flagged
            # ``throttled`` so the runner tail-requeues with the retry budget
            # intact, instead of occupying a worker through every backoff.
            error_msg = str(e)
            bind_context(ctx).warning(f"Task throttled ({model_key}): {error_msg}")
            result.status = TaskStatus.FAILED
            result.error = error_msg
            result.error_category = ErrorCategory.RATE_LIMIT
            result.throttled = True

            _update_global_task_progress_failed(
                progress,
                progress_task_id,
                model_key,
                task.task_id,
                progress_tokens,
                retry_count=retry_count,
                max_retries=self.max_retries,
                error_msg=error_msg,
                category=ErrorCategory.RATE_LIMIT,
            )
            return result

        except Exception as e:
            error_msg = str(e)
            category = classify_error_message(error_msg)
            self.log_task_failure(task.task_id, model_key, error_msg, category)

            if self.verbose:
                bind_context(ctx).bind(error_category=category.value).error(
                    f"API Call Failed: "
                    f"error={error_msg}, "
                    f"provider={model_config.provider}, "
                    f"model={model_config.model}"
                )

            result.status = TaskStatus.FAILED
            result.error = error_msg
            result.error_category = category

            _update_global_task_progress_failed(
                progress,
                progress_task_id,
                model_key,
                task.task_id,
                progress_tokens,
                retry_count=retry_count,
                max_retries=self.max_retries,
                error_msg=error_msg,
                category=category,
            )
            return result
