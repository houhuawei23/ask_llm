"""GlobalBatchProcessor implementation (multi-provider batch execution)."""

from __future__ import annotations

import os
import signal
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from loguru import logger
from rich.progress import Progress, TaskID

if TYPE_CHECKING:
    from ask_llm.config.manager import ConfigManager
    from ask_llm.config.unified_config import RateLimitConfig

from ask_llm.core.constants import (
    DEFAULT_BATCH_FALLBACK_MODEL,
    DEFAULT_MIN_OUTPUT_TOKENS,
    OUTPUT_TOKEN_MULTIPLIERS,
    TaskKind,
)
from ask_llm.core.protocols import LLMProviderProtocol
from ask_llm.engine.concurrent import BoundedRetryRunner, RunMetrics
from ask_llm.engine.error_keywords import classify_error_message
from ask_llm.engine.progress_presenter import NullProgressPresenter, ProgressPresenter
from ask_llm.engine.provider_manager import build_provider_cache
from ask_llm.engine.task_executor import TaskExecutor
from ask_llm.engine.task_models import (
    AttemptRecord,
    BatchResult,
    BatchTask,
    ModelConfig,
    TaskStatus,
    estimate_batch_task_tokens,
)
from ask_llm.engine.telemetry import LogContext, bind_context
from ask_llm.utils.preflight import shorten_message
from ask_llm.utils.rate_limiter import get_global_rate_limiter

# Retry-warning log lines carry a bounded reason snippet so one provider's
# HTML error dump cannot flood the console.
_RETRY_REASON_CHARS = 120


def estimate_output_tokens(task_kind: str, input_tokens: int) -> int:
    """
    Estimate expected output tokens based on task type and input tokens.

    Args:
        task_kind: Type of task (e.g., 'paper_explain', 'translation')
        input_tokens: Estimated input token count

    Returns:
        Estimated output token count
    """
    if input_tokens <= 0:
        return DEFAULT_MIN_OUTPUT_TOKENS

    try:
        kind = TaskKind(task_kind)
    except ValueError:
        # Unknown task kind, use default batch multiplier
        kind = TaskKind.BATCH
    multiplier = OUTPUT_TOKEN_MULTIPLIERS.get(kind, OUTPUT_TOKEN_MULTIPLIERS[TaskKind.BATCH])

    return int(input_tokens * multiplier)


def rate_limit_config_from(config_manager: ConfigManager) -> RateLimitConfig:
    """Extract the rate-limit section from the config manager's unified config."""
    return config_manager.unified_config.rate_limits


class GlobalBatchProcessor:
    """Process batch tasks across multiple models concurrently."""

    def __init__(
        self,
        max_workers: int = 5,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        retry_delay_max: float = 10.0,
        verbose: bool = False,
        stream_api: bool = True,
        rate_limit_config: RateLimitConfig | None = None,
    ):
        """
        Initialize global batch processor.

        Args:
            max_workers: Maximum number of concurrent workers across all models
            max_retries: Maximum number of retries for failed tasks
            retry_delay: Initial delay between retries (exponential backoff)
            retry_delay_max: Maximum retry delay cap in seconds
            verbose: Enable verbose output with detailed API call information
            stream_api: Use streaming API calls; disable for higher batch throughput.
            rate_limit_config: Optional rate-limit configuration. When None the
                limiter falls back to ``GlobalRateLimiter.DEFAULT_LIMITS`` —
                limiting is never fully off (M7: the docstring used to claim
                ``None`` disabled rate limiting, which it does not).
        """
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.retry_delay_max = retry_delay_max
        self.rate_limit_config = rate_limit_config
        # Configure (and own) the process limiter here — the single point that
        # knows the rate_limit_config — and hand it to the executor explicitly.
        self._rate_limiter = get_global_rate_limiter(rate_limit_config)
        self._task_executor = TaskExecutor(
            verbose=verbose,
            stream_api=stream_api,
            rate_limiter=self._rate_limiter,
            max_retries=max_retries,
        )
        self.last_metrics: RunMetrics | None = None

    @property
    def auth_error_logged(self) -> bool:
        # Delegates to the executor; the translators inspect this to detect
        # a batch-wide authentication failure across parallel workers.
        return self._task_executor.auth_error_logged

    def _build_lanes(self, tasks: list[BatchTask]) -> dict[str, tuple[int, list[BatchTask]]]:
        """Partition tasks into per-(provider, model) lanes (audit 3.3 / M6).

        Each lane gets its own worker pool sized ``min(max_workers, burst)``
        for THAT provider/model, so a tight provider only throttles its own
        concurrency. The previous global min-burst cap let a single
        low-burst provider in a mixed batch drag every other provider down to
        its limit (and a single-provider batch to the same effective cap).
        """
        limiter = self._rate_limiter
        grouped: dict[str, list[BatchTask]] = {}
        lane_bounds: dict[str, tuple[str, str]] = {}
        for task in tasks:
            if task.model_settings is None:
                key = "unknown:unknown"
                provider: str | None = None
                model: str | None = None
            else:
                provider = task.model_settings.provider
                model = task.model_settings.model
                key = f"{provider.lower()}:{model.lower()}"
            grouped.setdefault(key, []).append(task)
            if provider is not None and model is not None:
                lane_bounds[key] = (provider, model)

        lanes: dict[str, tuple[int, list[BatchTask]]] = {}
        for key, lane_tasks in grouped.items():
            bound = lane_bounds.get(key)
            burst = limiter.burst_for(*bound) if bound else self.max_workers
            workers = max(1, min(self.max_workers, burst))
            lanes[key] = (workers, lane_tasks)
        return lanes

    def _process_single_global_task(
        self,
        task: BatchTask,
        provider_cache: Mapping[str, LLMProviderProtocol],
        retry_count: int = 0,
        progress: Progress | None = None,
        progress_task_id: TaskID | None = None,
        input_tokens: int | None = None,
        attempt_history_by_task: dict[int, list[AttemptRecord]] | None = None,
    ) -> BatchResult:
        """Attempt exactly one provider/model execution of a task.

        Retry semantics live entirely in the :class:`BoundedRetryRunner`: it
        drives ``retry_count`` and the backoff heap, and consults
        ``is_retryable_error`` on the failure message so terminal errors
        (auth, content policy, billing, ...) are never retried. The worker
        itself is stateless between calls.

        ``attempt_history_by_task`` threads the flat attempt records across
        runner retries. May be ``None`` for an isolated call.

        Returns:
            Batch result for this attempt (success or failure).
        """
        if not task.model_settings:
            raise ValueError("Task must have model_settings for global batch processing")

        # Flat attempt records (not BatchResults) — keeps the object graph acyclic
        # by construction, so no manual cycle-guard slicing is needed. See B7.
        history: list[AttemptRecord] = (
            attempt_history_by_task.setdefault(task.task_id, [])
            if attempt_history_by_task is not None
            else []
        )

        result = self._task_executor.try_run_with_config(
            task,
            task.model_settings,
            provider_cache,
            retry_count,
            progress,
            progress_task_id,
            input_tokens,
        )

        history.append(AttemptRecord.from_result(result))
        # History holds the *preceding* attempts; the current step's own record
        # (always the last element) is excluded from the result's attempt_history.
        result.attempt_history = history[:-1]
        return result

    def process_global_tasks(
        self,
        tasks: list[BatchTask],
        config_manager: ConfigManager,
        show_progress: bool = True,
        on_result: Callable[[BatchResult], None] | None = None,
    ) -> list[BatchResult]:
        """
        Process multiple tasks across different models concurrently.

        Args:
            tasks: List of batch tasks, each with model_settings
            config_manager: Configuration manager instance
            show_progress: Whether to show progress bars
            on_result: Optional main-thread callback fired after each result,
                so callers can persist incremental checkpoint progress (D6).

        Returns:
            List of batch results
        """
        default_model = (
            tasks[0].model_settings.model
            if tasks and tasks[0].model_settings
            else DEFAULT_BATCH_FALLBACK_MODEL
        )
        # M11/M5: tokenize each task's full prompt exactly once via the shared
        # estimator. Sorting and the progress-meta build used to expand+encode
        # the whole batch twice.
        task_estimates: list[tuple[BatchTask, int]] = estimate_batch_task_tokens(
            tasks, default_model
        )
        task_estimates.sort(key=lambda pair: pair[1], reverse=True)
        pending_tasks = [task for task, _ in task_estimates]

        # Pre-build provider cache to avoid per-task adapter creation and ConfigManager mutation
        provider_cache = build_provider_cache(pending_tasks, config_manager)

        # Audit 3.3 (M6): per-(provider, model) lanes. Each lane runs its own
        # bounded pool sized by its own burst limit, so a tight provider no
        # longer pins the whole batch to its concurrency ceiling. Lanes execute
        # concurrently; the longest-first ordering is preserved within a lane.
        lanes = self._build_lanes(pending_tasks)
        total_slots = sum(min(workers, len(lane_tasks)) for workers, lane_tasks in lanes.values())

        # B6 / P1.3: progress UI is a pool of per-worker bars, owned by a
        # presenter. Bars scale with the worker count, not the task count -- N=1000
        # tasks no longer render 1000 live bars. The presenter acquires a slot,
        # relabels its bar for the task, and releases it when done.
        if show_progress:
            # Pre-calculate per-task display metadata (input tokens, est. output,
            # model key) so a worker can relabel its bar instantly when it picks
            # the task up.
            task_meta: dict[int, tuple[int, int, str]] = {}
            for task, input_token_estimate in task_estimates:
                estimated_output = estimate_output_tokens(
                    task.task_kind,
                    input_token_estimate,
                )
                model_key = (
                    task.model_settings.model_key if task.model_settings else "unknown/model"
                )
                task_meta[task.task_id] = (input_token_estimate, estimated_output, model_key)
            num_slots = max(1, min(total_slots, len(pending_tasks)))
            presenter: ProgressPresenter | NullProgressPresenter = ProgressPresenter(
                task_meta, num_slots
            )
        else:
            presenter = NullProgressPresenter()

        presenter.start()

        # Flat attempt records accumulated across runner retries (B1 / P1.1).
        # Shared across lanes; keys are disjoint per task so concurrent
        # setdefault/append from lane threads never interleave on one entry.
        attempt_history_by_task: dict[int, list[AttemptRecord]] = {}

        # Audit 3.3: cooperative interrupt. The SIGINT handler lives on the
        # main thread and sets a shared stop event; every lane runner observes
        # it, stops scheduling, drains in-flight work, and reports abandoned
        # tasks. The prior handler is restored immediately so a second Ctrl-C
        # hard-kills.
        stop_event = threading.Event()
        install_handler = threading.current_thread() is threading.main_thread()
        prev_handler = signal.getsignal(signal.SIGINT) if install_handler else None

        def _request_stop(_signum: int, _frame: Any) -> None:
            stop_event.set()
            if prev_handler is not None:
                signal.signal(signal.SIGINT, prev_handler)

        if install_handler:
            signal.signal(signal.SIGINT, _request_stop)

        def _on_retry_scheduled(task: BatchTask, failed_result: BatchResult, delay: float) -> None:
            # Visible at the default log level: a silent retry looked like the
            # whole run had died (frozen "Processing..." bar + nothing logged).
            category = (
                failed_result.error_category.value
                if failed_result.error_category is not None
                else "unknown"
            )
            reason = shorten_message(failed_result.error or category, max_chars=_RETRY_REASON_CHARS)
            bind_context(LogContext(task_id=task.task_id, phase="global_batch")).warning(
                f"Task {task.task_id} attempt {failed_result.retry_count + 1}/"
                f"{self.max_retries + 1} failed ({category}: {reason}); "
                f"retry {failed_result.retry_count + 2}/{self.max_retries + 1} in {delay:.1f}s"
            )

        def _on_worker_exception(task: BatchTask, exc: BaseException) -> BatchResult:
            error_msg = f"Unexpected error: {exc!s}"
            category = classify_error_message(error_msg)
            bind_context(LogContext(task_id=task.task_id, phase="global_batch")).bind(
                error_category=category.value
            ).error(f"Unexpected error processing task: {exc}")
            # Note: progress update is handled by _process_single_task/_process_single_global_task exception handler
            # This callback is for exceptions that escape before any progress is set
            return BatchResult(
                task_id=task.task_id,
                prompt=task.prompt,
                content=task.content,
                output_filename=task.output_filename,
                model_settings=task.model_settings
                or ModelConfig(provider="unknown", model="unknown"),
                status=TaskStatus.FAILED,
                error=error_msg,
                error_category=category,
            )

        def _make_interrupted_result(task: BatchTask) -> BatchResult:
            # Audit 3.2: an explicit failure record for every task the
            # interrupt abandoned, so summaries/reports/checkpoint all see
            # it (resume re-runs it because it is absent from
            # completed_task_ids).
            return BatchResult(
                task_id=task.task_id,
                prompt=task.prompt,
                content=task.content,
                output_filename=task.output_filename,
                model_settings=task.model_settings
                or ModelConfig(provider="unknown", model="unknown"),
                status=TaskStatus.FAILED,
                error="Interrupted (Ctrl-C) before completion",
                error_category=classify_error_message("interrupted"),
            )

        lane_results: list[BatchResult] = []
        lane_metrics: list[RunMetrics] = []
        lane_errors: list[BaseException] = []
        lane_lock = threading.Lock()

        def _run_lane(lane_tasks: list[BatchTask], lane_workers: int) -> None:
            runner: BoundedRetryRunner[BatchTask, BatchResult] = BoundedRetryRunner(
                max_workers=lane_workers,
                max_retries=self.max_retries,
                retry_delay=self.retry_delay,
                retry_delay_max=self.retry_delay_max,
                stop_event=stop_event,
                # Single SIGINT owner: the outer handler installed above (main
                # thread) signals ``stop_event``; the runner must not install
                # its own handler or a second Ctrl-C would need three presses.
                install_sigint_handler=False,
            )

            def _worker(task: BatchTask, retry_count: int) -> BatchResult:
                progress_task_id, input_tokens, slot_idx = presenter.acquire(task.task_id)
                try:
                    return self._process_single_global_task(
                        task,
                        provider_cache,
                        retry_count,
                        presenter.progress,
                        progress_task_id,
                        input_tokens,
                        attempt_history_by_task,
                    )
                finally:
                    presenter.release(slot_idx)

            try:
                results, metrics = runner.run_with_metrics(
                    lane_tasks,
                    _worker,
                    is_failed=lambda r: r.status == TaskStatus.FAILED,
                    error_message=lambda r: r.error or "",
                    retry_count_from_result=lambda r: r.retry_count,
                    is_throttled=lambda r: r.throttled,
                    on_worker_exception=_on_worker_exception,
                    on_retry_scheduled=_on_retry_scheduled,
                    on_result=on_result,
                    order_key=lambda r: r.task_id,
                    make_interrupted_result=_make_interrupted_result,
                )
            except BaseException as exc:
                with lane_lock:
                    lane_errors.append(exc)
                return
            with lane_lock:
                lane_results.extend(results)
                lane_metrics.append(metrics)

        try:
            if len(lanes) == 1:
                # Single lane: run inline on the calling (main) thread — the
                # shared stop_event above is the only stop channel (the runner
                # installs no SIGINT handler of its own).
                _workers, only_tasks = next(iter(lanes.values()))
                _run_lane(only_tasks, _workers)
            else:
                lane_threads = [
                    threading.Thread(
                        target=_run_lane,
                        args=(lane_tasks, workers),
                        name=f"ask-llm-lane-{key}",
                        daemon=False,
                    )
                    for key, (workers, lane_tasks) in lanes.items()
                ]
                for thread in lane_threads:
                    thread.start()
                try:
                    for thread in lane_threads:
                        thread.join()
                except KeyboardInterrupt:
                    # First Ctrl-C took the cooperative path (stop_event → drain
                    # → checkpoint). A second one must actually escape: lane
                    # executors block interpreter shutdown joining in-flight API
                    # calls (up to the request timeout), so waiting again would
                    # defeat the escape hatch. Hard-exit (130 = SIGINT).
                    presenter.stop()
                    logger.error("Second interrupt — exiting immediately.")
                    os._exit(130)
        finally:
            if install_handler and prev_handler is not None:
                signal.signal(signal.SIGINT, prev_handler)
            presenter.stop()

        if lane_errors:
            raise lane_errors[0]

        self.last_metrics = RunMetrics(
            total_tasks=len(pending_tasks),
            successful=sum(1 for r in lane_results if r.status != TaskStatus.FAILED),
            failed=sum(1 for r in lane_results if r.status == TaskStatus.FAILED),
            retried=sum(m.retried for m in lane_metrics),
            total_latency=max((m.total_latency for m in lane_metrics), default=0.0),
            interrupted=any(m.interrupted for m in lane_metrics),
            abandoned=sum(m.abandoned for m in lane_metrics),
        )

        lane_results.sort(key=lambda r: r.task_id)
        return lane_results
