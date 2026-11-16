"""Tests for interactive API-key handling (no-write policy, env leak).

Fact-source refactor: keys are never written to any config file — provider
data lives in the API-Providers fact source, so interactive persistence is
the user's environment variable. Covers the env-leak guard for the chat
``!shell`` escape and the (still comment-preserving) ``set_config_value``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ask_llm.engine.chat import ChatSession
from ask_llm.utils.api_key_gate import provider_env_var_name
from ask_llm.utils.interactive_config import InteractiveConfigHelper

# The helper's no-write helpers don't touch config_manager; None keeps the
# unit test free of config-loading scaffolding.
_HELPER = InteractiveConfigHelper(None)


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class TestNoApiKeyPersistence:
    def test_manual_key_hint_names_env_var_only(self):
        """The hint must point at the env var, never at a config file."""
        hint = _HELPER._manual_key_hint("deepseek")
        assert provider_env_var_name("deepseek") in hint
        assert "providers.yml" not in hint
        assert "config" not in hint.lower()

    def test_nothing_is_written_under_config_dir(self, tmp_path):
        """Regression: the old _save_api_key_to_config path is gone entirely."""
        import ask_llm.utils.interactive_config as ic

        assert not hasattr(ic.InteractiveConfigHelper, "_save_api_key_to_config")
        assert not hasattr(ic.InteractiveConfigHelper, "_seed_user_providers_yml")
        assert not (tmp_path / ".config" / "ask_llm" / "providers.yml").exists()


class TestShellEnvScrub:
    def test_shell_spawn_env_strips_provider_key(self, monkeypatch):
        """The !shell escape must not leak the interactively injected key."""

        class _Provider:
            name = "deepseek"
            default_model = "deepseek-chat"

        session = ChatSession(_Provider())
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret")
        env = session._scrubbed_shell_env()
        assert "DEEPSEEK_API_KEY" not in env
        # Other env is untouched.
        assert env.get("HOME") is not None


class TestAudit53SetConfigValue:
    """Plan 5.3: comment-preserving config set, atomic + mode honored."""

    @staticmethod
    def _write(tmp_path: Path, content: str) -> Path:
        p = tmp_path / "default_config.yml"
        p.write_text(content, encoding="utf-8")
        return p

    def test_set_preserves_comments_and_other_sections(self, tmp_path):
        from ask_llm.utils.interactive_config import set_config_value

        original = (
            "# my config\n"
            "translation:\n"
            "  max_chunk_tokens: 2000  # keep this comment\n"
            "  style: formal\n"
            "batch:\n"
            "  # inline note above threads\n"
            "  threads: 5\n"
        )
        path = self._write(tmp_path, original)

        preserved = set_config_value(path, "translation.max_chunk_tokens", "3000")

        assert preserved is True
        text = path.read_text(encoding="utf-8")
        assert "# my config" in text
        assert "# keep this comment" in text
        assert "# inline note above threads" in text
        assert "3000" in text
        assert "threads: 5" in text
        assert "style: formal" in text

    def test_set_quotes_numeric_secret_as_string(self, tmp_path):
        from ask_llm.utils.interactive_config import set_config_value

        path = self._write(tmp_path, "providers:\n  x:\n    api_key: abc\n")
        set_config_value(path, "providers.x.api_key", "123456")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["providers"]["x"]["api_key"] == "123456"
        assert "'123456'" in path.read_text(encoding="utf-8")

    def test_set_parses_scalars_in_place(self, tmp_path):
        from ask_llm.utils.interactive_config import set_config_value

        path = self._write(tmp_path, "translation:\n  max_chunk_tokens: 2000  # budget\n")
        set_config_value(path, "translation.max_chunk_tokens", "3000")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["translation"]["max_chunk_tokens"] == 3000
        assert "# budget" in path.read_text(encoding="utf-8")

    def test_missing_key_falls_back_to_dump_rewrite(self, tmp_path):
        from ask_llm.utils.interactive_config import set_config_value

        path = self._write(tmp_path, "# header comment\nproviders:\n  x:\n    api_key: a\n")
        preserved = set_config_value(path, "providers.new.api_key", "sk-n")

        assert preserved is False
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["providers"]["new"]["api_key"] == "sk-n"
        assert data["providers"]["x"]["api_key"] == "a"
