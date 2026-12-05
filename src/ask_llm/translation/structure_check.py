"""Translation-specific bridge over :mod:`ask_llm.core.structure_fingerprint`.

The core fingerprint helper is pure (no engine or domain types) so it can be
used by both ``batch`` and ``translation`` without breaking the layering guard.
This module adds the translation concerns: unwrap a model payload, compare it
with the source chunk, turn a loss into a clear warning, and expose the
pre-checkpoint validation hook used by ``run_with_checkpoint``.
"""

from __future__ import annotations

from loguru import logger

from ask_llm.core.structure_fingerprint import StructureCheck, compare_structure
from ask_llm.engine.task_models import BatchResult, TaskStatus
from ask_llm.translation.response_parser import unwrap_translation_payload


def check_result_structure(result: BatchResult) -> StructureCheck | None:
    """Compare one successful result's translation with its source chunk.

    Args:
        result: A completed batch result carrying ``content`` (source) and
            ``response`` (model output).

    Returns:
        A :class:`StructureCheck`, or ``None`` when the result is not a
        successful non-empty translation (nothing to compare).
    """
    if result.status != TaskStatus.SUCCESS:
        return None
    response = result.response or ""
    if not response.strip():
        return None
    translated = unwrap_translation_payload(response).strip()
    return compare_structure(result.task_id, result.content or "", translated)


def log_structure_loss(check: StructureCheck) -> None:
    """Emit the canonical warning for a structurally incomplete translation."""
    logger.warning(f"[structure-check] {check.message()}")


def validate_result_structure(result: BatchResult) -> str | None:
    """Pre-checkpoint gate: return a rejection reason, or ``None`` when safe.

    Passed to :func:`ask_llm.batch.command_runner.run_with_checkpoint` so the
    check runs *before* ``checkpoint.merge()``: a structurally incomplete chunk
    must never be recorded as SUCCESS, otherwise ``--resume`` skips it forever.
    """
    check = check_result_structure(result)
    if check is None or check.ok:
        return None
    log_structure_loss(check)
    return check.message()


def structure_losses(results: list[BatchResult]) -> list[StructureCheck]:
    """Collect all structurally incomplete successful results (pure, no logging).

    Used at export time as a second gate so direct callers of
    ``TranslationExporter`` / non-text export formats still surface a loss.

    Args:
        results: Per-chunk results for one file.

    Returns:
        The failing :class:`StructureCheck` objects, in result order.
    """
    losses: list[StructureCheck] = []
    for result in results:
        check = check_result_structure(result)
        if check is not None and not check.ok:
            losses.append(check)
    return losses
