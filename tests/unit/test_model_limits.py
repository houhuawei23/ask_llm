"""Tests for fact-source model limits and max_tokens resolution."""

from pathlib import Path

import pytest

from ask_llm.utils.model_limits import (
    ModelLimits,
    load_providers_model_limits,
    resolve_paper_max_tokens,
)

from tests.conftest import FAKE_PROVIDERS_DIR


def test_load_providers_model_limits_from_fixture():
    """Fact-source catalog limits parse into ModelLimits."""
    limits, used = load_providers_model_limits(FAKE_PROVIDERS_DIR)
    assert used == FAKE_PROVIDERS_DIR
    # alpha-max card: max_output.default=8192 (max_output_default), maximum=32768
    assert limits["alpha-max-default"] == ModelLimits(131072, 8192, 32768)


def test_resolve_paper_max_tokens_from_catalog():
    limits = {
        "deepseek-chat": ModelLimits(128000, 4096, 8192),
        "deepseek-reasoner": ModelLimits(128000, 4096, 64000),
    }
    assert resolve_paper_max_tokens("deepseek-chat", 65536, limits) == 8192
    assert resolve_paper_max_tokens("deepseek-reasoner", 100000, limits) == 64000
    reasoner_hi = {
        "deepseek-reasoner": ModelLimits(128000, 4096, 65536),
    }
    assert resolve_paper_max_tokens("deepseek-reasoner", 100000, reasoner_hi) == 65536
    assert resolve_paper_max_tokens("deepseek-chat", 4000, limits) == 4000
    assert resolve_paper_max_tokens(None, 16000, limits) == 16000
    assert resolve_paper_max_tokens("gpt-4o", 32000, limits) == 32000
    kimi_limits = {
        "kimi-k2-0711-preview": ModelLimits(256000, 8000, 32000),
    }
    assert resolve_paper_max_tokens("kimi-k2-0711-preview", 65536, kimi_limits) == 32000


def test_resolve_paper_max_tokens_unknown_deepseek_fallback():
    assert resolve_paper_max_tokens("deepseek-unknown", 65536, {}) == 8192


def test_default_fact_source_loads():
    """The conftest fixture fact source (via ASK_LLM_PROVIDERS_DIR) parses."""
    limits, path = load_providers_model_limits()
    assert path == FAKE_PROVIDERS_DIR
    assert "alpha-max-default" in limits


class TestAudit44DeepseekCapPrecedence:
    """Audit 4.4: the substring 8192 clamp yields to an explicit catalog maximum."""

    def test_unknown_deepseek_with_declared_maximum_not_clamped(self):
        from ask_llm.utils.model_limits import ModelLimits

        limits = {"my-deepseek-proxy-v3": ModelLimits(128000, 8192, 32768)}
        assert resolve_paper_max_tokens("my-deepseek-proxy-v3", 65536, limits) == 32768

    def test_unknown_deepseek_without_declared_maximum_still_clamped(self):
        assert resolve_paper_max_tokens("deepseek-unknown", 65536, {}) == 8192

    def test_exact_known_ids_keep_hard_api_cap(self):
        """Verified API caps apply even when the catalog says otherwise."""
        from ask_llm.utils.model_limits import ModelLimits

        limits = {"deepseek-chat": ModelLimits(128000, 8192, 999999)}
        assert resolve_paper_max_tokens("deepseek-chat", 65536, limits) == 8192
