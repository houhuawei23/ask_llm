"""Tests for error classification and structured logging context."""

import pytest

from ask_llm.engine.error_keywords import (
    ErrorCategory,
    classify_error_message as classify_error,
)
from ask_llm.engine.telemetry import LogContext, bind_context


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("401 Unauthorized", ErrorCategory.AUTHENTICATION),
        ("Authentication failed", ErrorCategory.AUTHENTICATION),
        ("invalid api key", ErrorCategory.AUTHENTICATION),
        ("429 Too Many Requests", ErrorCategory.RATE_LIMIT),
        ("rate limit exceeded", ErrorCategory.RATE_LIMIT),
        ("Request timed out", ErrorCategory.TIMEOUT),
        ("deadline exceeded", ErrorCategory.TIMEOUT),
        ("content filter triggered", ErrorCategory.CONTENT_FILTER),
        ("moderation policy violation", ErrorCategory.CONTENT_FILTER),
        ("model not found", ErrorCategory.MODEL_ERROR),
        ("context length too long", ErrorCategory.MODEL_ERROR),
        ("connection refused", ErrorCategory.NETWORK_ERROR),
        ("DNS lookup failed", ErrorCategory.NETWORK_ERROR),
        ("Provider not found in cache", ErrorCategory.VALIDATION_ERROR),
        ("some random failure", ErrorCategory.UNKNOWN),
        ("", ErrorCategory.UNKNOWN),
        (None, ErrorCategory.UNKNOWN),
    ],
)
def test_classify_error(message, expected):
    assert classify_error(message) == expected


def test_log_context_defaults():
    ctx = LogContext(task_id=1, provider="deepseek", model="deepseek-chat")
    assert ctx.task_id == 1
    assert ctx.provider == "deepseek"
    assert ctx.model == "deepseek-chat"
    assert ctx.attempt == 1
    assert ctx.request_id
    extra = ctx.to_extra()
    assert extra["task_id"] == 1
    assert extra["provider"] == "deepseek"


def test_bind_context_returns_bound_logger():
    logger = bind_context(LogContext(task_id=42))
    assert logger is not None
