"""Shared batch checkpoint lifecycle (P4.1).

One canonical implementation of the create → optional resume load → filter
completed → run → merge → mark failed → save → unlink-on-full-success flow
previously copied (with drift) into ``batch_service`` and
``translation_service``. Both services now delegate here.

Canonical decisions where the copies drifted:
- Early return with everything already completed: the checkpoint is **kept**
  (batch behavior) — the caller still holds prior results and may want the
  file for auditing; translation previously unlinked it.
- Unlink happens only on a non-interrupted run with zero failures.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from loguru import logger

from ask_llm.batch.checkpoint import BatchCheckpoint
from ask_llm.batch.processor import GlobalBatchProcessor, rate_limit_config_from
from ask_llm.config.manager import ConfigManager
from ask_llm.engine.task_models import BatchResult, BatchTask, TaskStatus
from ask_llm.utils.api_key_gate import ensure_resolved_provider_keys

# D6: persist incremental checkpoint progress every N successful results so a
# hard kill (SIGKILL/OOM) loses at most ~N results instead of the whole run.
# M3/2.25: the interval grows with checkpoint size (bounded [10, 50]) so a
# 1000-chunk run doesn't rewrite its ever-larger JSON every 10 results —
# quadratic bytes written for shrinking loss-window value.
_INCREMENTAL_SAVE_EVERY = 10
_MAX_INCREMENTAL_SAVE_EVERY = 50


def run_global_batch_tasks(
    tasks: list[BatchTask],
    config_manager: ConfigManager,
    *,
    max_workers: int,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    retry_delay_max: float = 10.0,
    verbose: bool = False,
    show_progress: bool = True,
    clamp_workers_to_task_count: bool = False,
    stream_api: bool = True,
    on_result: Callable[[BatchResult], None] | None = None,
) -> tuple[list[BatchResult], GlobalBatchProcessor]:
    """Create a GlobalBatchProcessor and run process_global_tasks.

    The single entry point for every paid fan-out (batch / trans / paper /
    notebook): the API-key gate, rate-limit wiring and processor construction
    live only here.

    When ``clamp_workers_to_task_count`` is True (e.g. paper explain), worker count is
    ``max(1, min(max_workers, len(tasks)))`` so we do not over-allocate threads for few jobs.

    For translation-style workloads with a fixed thread pool size, pass
    ``clamp_workers_to_task_count=False`` (default); the executor will not use extra threads anyway.

    ``on_result`` (D6) is forwarded to the runner so callers (e.g.
    ``run_with_checkpoint``) can persist incremental checkpoint progress.

    Raises:
        UnresolvedAPIKeyError: if any task's provider has a missing or unresolved
            API key (fail fast before fanning out concurrent calls).
    """
    # Fail fast: never fan out batch/trans/paper calls with an unresolved key.
    providers = [t.model_settings.provider for t in tasks if t.model_settings]
    ensure_resolved_provider_keys(config_manager, providers)

    n = len(tasks)
    if clamp_workers_to_task_count and n > 0:
        effective_workers = max(1, min(max_workers, n))
    else:
        effective_workers = max(1, max_workers)

    processor = GlobalBatchProcessor(
        max_workers=effective_workers,
        max_retries=max_retries,
        retry_delay=retry_delay,
        retry_delay_max=retry_delay_max,
        verbose=verbose,
        stream_api=stream_api,
        rate_limit_config=rate_limit_config_from(config_manager),
    )
    results = processor.process_global_tasks(
        tasks, config_manager, show_progress=show_progress, on_result=on_result
    )
    return results, processor


def compute_checkpoint_digest(
    config_path: str | Path | None = None,
    tasks: Sequence[BatchTask] | None = None,
) -> str:
    """Digest the run's defining inputs for checkpoint consistency checks.

    Hashes the config/input file *content* (never just its path — a path-only
    digest made resume validation a no-op, H9) plus each task's prompt,
    content, model and sampling params (temperature/top_p/max_tokens,
    L2/2.25), so editing any of them between runs invalidates the old
    checkpoint instead of silently mis-mapping prior results onto new tasks.
    """
    h = hashlib.sha256()
    if config_path is not None:
        p = Path(config_path)
        if p.is_file():
            h.update(p.read_bytes())
        else:
            h.update(str(config_path).encode("utf-8"))
    for t in tasks or ():
        h.update(b"\x1f")
        h.update((t.prompt or "").encode("utf-8"))
        h.update(b"\x1e")
        h.update((t.content or "").encode("utf-8"))
        h.update(b"\x1e")
        # L2/2.25: sampling params are part of the run's identity — resuming
        # with a different temperature/top_p/max_tokens must not silently keep
        # old results (breaks old checkpoints; the digest-mismatch message
        # tells users to re-run fresh, which is the safe failure).
        ms = t.model_settings
        if ms is not None:
            h.update((ms.model or "").encode("utf-8"))
            h.update(f"|{ms.temperature}|{ms.top_p}|{ms.max_tokens}".encode())
        else:
            h.update(b"|")
    return h.hexdigest()


@dataclass
class CheckpointRunOutcome:
    """Result of a checkpointed batch run."""

    results: list[BatchResult]  # prior + new successful results plus new failures
    checkpoint_path: str
    new_results: list[BatchResult] = field(default_factory=list)  # this run only
    new_failed: list[BatchResult] = field(default_factory=list)
    interrupted: bool = False
    all_previously_completed: bool = False  # nothing left to run
    checkpoint_deleted: bool = False
    # Task ids rejected by ``validate_result`` (e.g. structural loss). They are
    # FAILED and not checkpointed, but callers still need to know the file is a
    # *partial* translation rather than a generic failure.
    structure_rejected: list[int] = field(default_factory=list)
    processor: GlobalBatchProcessor | None = field(default=None, repr=False)


def run_with_checkpoint(
    *,
    command: str,
    config_digest: str,
    checkpoint_path: str,
    tasks: list[BatchTask],
    config_manager: ConfigManager,
    resume: bool,
    max_retries: int,
    retry_delay: float = 1.0,
    retry_delay_max: float = 10.0,
    max_workers: int,
    verbose: bool = False,
    show_progress: bool = True,
    clamp_workers_to_task_count: bool = False,
    stream_api: bool = True,
    validate_result: Callable[[BatchResult], str | None] | None = None,
) -> CheckpointRunOutcome:
    """Run *tasks* under the shared checkpoint lifecycle.

    Args:
        command: Command name recorded in the checkpoint ("batch" / "trans").
        config_digest: Digest of the source config/input recorded in the checkpoint.
        checkpoint_path: Where the checkpoint file lives.
        tasks: All tasks for the run (pre-resume-filtering).
        config_manager: Active config manager.
        resume: When True and *checkpoint_path* exists, completed tasks are
            filtered out and prior successful results are carried forward.
        max_retries / retry_delay / retry_delay_max: Retry policy for the runner.
        max_workers: Concurrency for the runner.
        verbose / show_progress / clamp_workers_to_task_count / stream_api:
            Forwarded to ``run_global_batch_tasks``.
        validate_result: Optional pre-merge gate called with each SUCCESS
            result. A non-None return value rejects the result: it is marked
            FAILED and never merged into the checkpoint, so ``--resume``
            re-runs it instead of skipping a structurally incomplete chunk.

    Returns:
        :class:`CheckpointRunOutcome` with merged results and lifecycle flags.
    """
    checkpoint = BatchCheckpoint.create(command=command, config_digest=config_digest)

    # M8/2.4: rerunning without --resume overwrites an existing checkpoint at
    # the same path. Preserve one generation as ``.bak`` (no rotation scheme)
    # so the previous run's progress is recoverable, and warn under --quiet.
    if not resume and Path(checkpoint_path).exists():
        logger.warning(
            f"[{command}] A checkpoint already exists at {checkpoint_path} and will be "
            f"overwritten by this run. Pass --resume to continue it instead."
        )
        try:
            Path(checkpoint_path).replace(str(checkpoint_path) + ".bak")
        except OSError as e:  # pragma: no cover - best-effort preservation
            logger.warning(f"[{command}] Could not back up existing checkpoint: {e}")

    # 1. Optional resume: load prior progress, filter completed tasks.
    if resume and Path(checkpoint_path).exists():
        loaded = cast(BatchCheckpoint, BatchCheckpoint.load(checkpoint_path))
        # H9: a checkpoint from a different command or a different input
        # (digest mismatch — old checkpoints stored only the config *path*)
        # must refuse to resume rather than mis-map old results onto new tasks.
        if loaded.command != command or loaded.config_digest != config_digest:
            raise ValueError(
                f"Checkpoint {checkpoint_path} does not match this run "
                f"(input or configuration changed since it was created). "
                f"Delete it and re-run without --resume to start fresh."
            )
        checkpoint = loaded
        remaining = [t for t in tasks if not checkpoint.is_completed(t.task_id)]
        if len(remaining) < len(tasks):
            logger.info(
                f"[{command}] Resuming: {len(tasks) - len(remaining)} tasks already completed, "
                f"{len(remaining)} remaining"
            )
        tasks = remaining

    # 2. Early return: everything already completed (checkpoint kept).
    if not tasks:
        return CheckpointRunOutcome(
            results=list(checkpoint.successful_results),
            new_results=[],
            new_failed=[],
            checkpoint_path=checkpoint_path,
            all_previously_completed=True,
        )

    # 3. Run remaining tasks, merging each success into the checkpoint
    # incrementally and saving periodically (D6). A hard kill (SIGKILL/OOM)
    # between saves then loses at most ``save_every`` results instead of the
    # whole run; the graceful Ctrl-C path (B5) already drains and reaches the
    # final save below.
    inc_state = {"since_save": 0}
    structure_rejected: list[int] = []
    # H2/2.25: on_result fires from per-lane worker threads in multi-lane runs,
    # so merge + counter + save must be atomic or two lanes can interleave
    # (older snapshot replacing a newer one on disk, or json.dumps iterating
    # successful_results while another lane appends to it).
    result_lock = threading.Lock()

    def _on_result(result: BatchResult) -> None:
        if result.status != TaskStatus.SUCCESS:
            return
        with result_lock:
            # Validate BEFORE merge: once a result is recorded as SUCCESS in
            # the checkpoint, --resume filters its task out forever. A failed
            # validation demotes the result to FAILED, so the final
            # mark_all_failed_for_retry/save path keeps it retryable.
            if validate_result is not None:
                try:
                    rejection = validate_result(result)
                except Exception as exc:  # fail closed on validator errors
                    rejection = f"structure validation error: {exc}"
                if rejection:
                    logger.warning(
                        f"[{command}] Rejecting task {result.task_id} before checkpoint "
                        f"merge: {rejection}"
                    )
                    result.status = TaskStatus.FAILED
                    result.error = rejection
                    structure_rejected.append(result.task_id)
                    return
            checkpoint.merge([result])
            inc_state["since_save"] += 1
            # M3/2.25: size-aware interval — bounded [10, 50] grows with the
            # checkpoint so large runs don't reserialize it every 10 results.
            n_done = len(checkpoint.successful_results)
            save_every = max(
                1, min(_MAX_INCREMENTAL_SAVE_EVERY, max(_INCREMENTAL_SAVE_EVERY, n_done // 10))
            )
            if inc_state["since_save"] >= save_every:
                checkpoint.save(checkpoint_path)
                inc_state["since_save"] = 0

    new_results, processor = run_global_batch_tasks(
        tasks,
        config_manager,
        max_workers=max_workers,
        max_retries=max_retries,
        retry_delay=retry_delay,
        retry_delay_max=retry_delay_max,
        verbose=verbose,
        show_progress=show_progress,
        clamp_workers_to_task_count=clamp_workers_to_task_count,
        stream_api=stream_api,
        on_result=_on_result,
    )

    # 4. Final persist: failed tasks + any successes merged since the last save.
    new_failed = [r for r in new_results if r.status == TaskStatus.FAILED]
    checkpoint.mark_all_failed_for_retry(new_failed)
    checkpoint.save(checkpoint_path)

    results = list(checkpoint.successful_results) + new_failed

    # 5. Unlink only on a clean, non-interrupted full success.
    metrics = getattr(processor, "last_metrics", None)
    interrupted = bool(getattr(metrics, "interrupted", False))
    checkpoint_deleted = False
    if interrupted:
        logger.warning(
            f"[{command}] Interrupted: {len(checkpoint.successful_results)} successful results "
            f"saved to checkpoint {checkpoint_path}; resume to continue"
        )
    elif not new_failed:
        Path(checkpoint_path).unlink(missing_ok=True)
        checkpoint_deleted = True

    return CheckpointRunOutcome(
        results=results,
        new_results=new_results,
        new_failed=new_failed,
        checkpoint_path=checkpoint_path,
        interrupted=interrupted,
        checkpoint_deleted=checkpoint_deleted,
        structure_rejected=structure_rejected,
        processor=processor,
    )
