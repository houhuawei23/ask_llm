"""Pytest configuration and fixtures."""

import tempfile
from pathlib import Path

import pytest
import yaml

from ask_llm.config.models import ProviderConfig
from ask_llm.core.models import ChatHistory, ChatMessage, MessageRole
from ask_llm.config.unified_config import UnifiedConfig

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FAKE_PROVIDERS_DIR = FIXTURES_DIR / "providers"


@pytest.fixture(autouse=True)
def _isolated_config_environment(monkeypatch, tmp_path):
    """Point every test at fixture data, never the developer's real config.

    Three sources of machine-dependent state would otherwise leak in:
    ``~/.config/ask_llm/config.yml`` (real default_provider/default_instance),
    the API-Providers fact source, and the absent default-provider fallback
    (removed in the fact-source refactor — a missing default is now fatal, so
    tests get a deterministic one via env unless they opt out). Tests that
    need their own values override these afterwards — a later
    ``monkeypatch.setenv`` / ``delenv`` wins.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ASK_LLM_PROVIDERS_DIR", str(FAKE_PROVIDERS_DIR))
    monkeypatch.setenv("ASK_LLM_DEFAULT_PROVIDER", "alpha")
    monkeypatch.delenv("ASK_LLM_DEFAULT_MODEL", raising=False)


@pytest.fixture(autouse=True)
def _reset_process_globals():
    """Reset process-wide mutable state around each test.

    The config context, the ``GlobalRateLimiter`` singleton, the provider
    adapter cache, the fact-source catalog cache and the TokenCounter warning
    de-dup sets all survive across tests otherwise, making results
    order-dependent: any test that calls ``set_config`` (or configures rate
    limits / warns about approximate tokenizers) leaks into every later test.
    Uses the public reset APIs (conftest hygiene, plan phase 6) instead of
    poking private attributes.
    """
    from ask_llm.config.context import reset_config
    from ask_llm.config.fact_source import clear_catalog_cache
    from ask_llm.utils.provider_cache import ProviderAdapterCache
    from ask_llm.utils.rate_limiter import GlobalRateLimiter
    from ask_llm.utils.token_counter import TokenCounter

    def _clear() -> None:
        reset_config()
        GlobalRateLimiter().reset()
        ProviderAdapterCache.clear()
        clear_catalog_cache()
        TokenCounter.clear_cache()
        TokenCounter._warned_approximate.clear()
        TokenCounter._warned_word_fallback = False

    _clear()
    yield
    _clear()


@pytest.fixture
def temp_dir():
    """Create temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_config_dict():
    """Sample configuration dictionary (default_config.yml format)."""
    return {
        "default_provider": "test_provider",
        "default_model": "test-model",
        "providers": {
            "test_provider": {
                "base_url": "https://api.test.com/v1",
                "api_key": "test-api-key-123",
                "default_model": "test-model",
                "models": [{"name": "test-model"}, {"name": "test-model-2"}],
                "api_temperature": 0.5,
                "api_top_p": 0.9,
            },
            "another_provider": {
                "base_url": "https://api.another.com/v1",
                "api_key": "another-api-key",
                "models": [{"name": "another-model"}],
                "api_temperature": 0.7,
            },
        },
        "general": {
            "default_prompt_template": "Test: {content}",
            "default_output_filename": "output.txt",
        },
        "translation": {"target_language": "zh", "threads": 5, "retries": 3},
        "batch": {"threads": 5, "retries": 3},
        "file": {"chunk_size": 8192, "default_output_suffix": "_output"},
        "format_heading": {"batch_size": 80, "concurrency": 4},
        "format_body": {"max_chunk_tokens": 2400, "concurrency": 4},
        "token": {"default_encoding": "cl100k_base"},
    }


@pytest.fixture
def sample_config_file(temp_dir, sample_config_dict):
    """Create sample config file."""
    config_path = temp_dir / "default_config.yml"
    with open(config_path, "w") as f:
        yaml.dump(sample_config_dict, f)
    return config_path


@pytest.fixture
def provider_config():
    """Sample provider config."""
    return ProviderConfig(
        api_provider="test",
        api_key="test-key",
        api_base="https://api.test.com/v1",
        models=["test-model"],
        api_temperature=0.5,
    )


@pytest.fixture
def unified_config(provider_config):
    """Sample app config."""
    return UnifiedConfig(
        default_provider="test", default_model="test-model", providers={"test": provider_config}
    )


@pytest.fixture
def sample_chat_history():
    """Sample chat history."""
    history = ChatHistory(provider="test", model="test-model")
    history.add_message(MessageRole.SYSTEM, "You are helpful")
    history.add_message(MessageRole.USER, "Hello")
    history.add_message(MessageRole.ASSISTANT, "Hi there!")
    return history
