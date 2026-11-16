"""Unit tests for configuration modules."""

import os
from pathlib import Path

import pytest
import yaml

from ask_llm.config.loader import ConfigLoader
from ask_llm.config.manager import ConfigManager
from ask_llm.config.unified_config import UnifiedConfig
from ask_llm.config.models import ProviderConfig


class TestConfigLoader:
    """Test ConfigLoader."""

    def test_load_valid_config(self, sample_config_file, sample_config_dict, monkeypatch):
        """Test loading valid config file."""
        monkeypatch.delenv("ASK_LLM_DEFAULT_PROVIDER", raising=False)
        load_result = ConfigLoader.load(sample_config_file)
        config = load_result.unified_config

        assert config.default_provider == "test_provider"
        assert "test_provider" in config.providers
        assert "another_provider" in config.providers
        assert load_result.unified_config.translation.threads == 5  # From sample_config

    def test_load_nonexistent_file(self, temp_dir):
        """Test loading non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            ConfigLoader.load(temp_dir / "nonexistent.yml")

    def test_provenance_records_winning_layer(self, sample_config_file):
        """P2.12: LoadResult.provenance names the layer that supplied each key."""
        try:
            os.environ["ASK_LLM_TRANSLATION_TARGET_LANGUAGE"] = "fr"
            load_result = ConfigLoader.load(sample_config_file)
            prov = load_result.provenance
            assert prov, "provenance should not be empty"
            # Env override wins over file layers.
            assert prov["translation.target_language"] == (
                "env:ASK_LLM_TRANSLATION_TARGET_LANGUAGE"
            )
            # Keys present in the user file are attributed to it.
            user_file_keys = [k for k, s in prov.items() if str(sample_config_file) in s]
            assert user_file_keys, "expected keys attributed to the user config file"
        finally:
            os.environ.pop("ASK_LLM_TRANSLATION_TARGET_LANGUAGE", None)

    def test_load_invalid_yaml(self, temp_dir):
        """Test loading invalid YAML raises error."""
        config_path = temp_dir / "invalid.yml"
        config_path.write_text("not valid yaml: [")

        with pytest.raises(ValueError):
            ConfigLoader.load(config_path)

    def test_load_missing_providers(self, temp_dir, monkeypatch):
        """An empty fact source with no inline providers is a clear error."""
        empty_dir = temp_dir / "providers"
        empty_dir.mkdir()
        monkeypatch.setenv("ASK_LLM_PROVIDERS_DIR", str(empty_dir))
        config_path = temp_dir / "bad_config.yml"
        with open(config_path, "w") as f:
            yaml.dump({"providers": {}}, f)  # Explicitly empty providers

        with pytest.raises(ValueError) as exc_info:
            ConfigLoader.load(config_path)
        assert "at least one provider" in str(exc_info.value)

    def test_empty_user_providers_merge_over_catalog(self, sample_config_file):
        """An empty providers block in the user file does NOT erase the
        fact-source catalog (deep-merge semantics)."""
        load_result = ConfigLoader.load(sample_config_file)
        # fixture catalog defines alpha/beta-local via conftest env
        assert "alpha" in load_result.unified_config.providers

    def test_load_unsupported_format(self, temp_dir):
        """Test loading unsupported file format raises error."""
        config_path = temp_dir / "config.json"
        config_path.write_text('{"providers": {}}')

        with pytest.raises(ValueError) as exc_info:
            ConfigLoader.load(config_path)
        assert "Unsupported config file format" in str(exc_info.value)

    def test_unknown_top_level_section_rejected(self, sample_config_dict, temp_dir):
        """A typo'd top-level section must fail fast instead of being ignored."""
        bad = {**sample_config_dict, "translationn": {"target_language": "zh"}}
        config_path = temp_dir / "typo.yml"
        with open(config_path, "w") as f:
            yaml.dump(bad, f)

        with pytest.raises(ValueError) as exc_info:
            ConfigLoader.load(config_path)
        assert "translationn" in str(exc_info.value)

    def test_removed_text_splitter_section_now_errors(self, sample_config_dict, temp_dir):
        """text_splitter (removed in 2.22) is rejected as an unknown section."""
        cfg = {**sample_config_dict, "text_splitter": {"max_chunk_size": 2000}}
        config_path = temp_dir / "legacy.yml"
        with open(config_path, "w") as f:
            yaml.dump(cfg, f)

        with pytest.raises(ValueError) as exc_info:
            ConfigLoader.load(config_path)
        assert "text_splitter" in str(exc_info.value)

    def test_env_var_override(self, sample_config_file):
        """Test ASK_LLM_* environment variables override config."""
        try:
            os.environ["ASK_LLM_TRANSLATION_TARGET_LANGUAGE"] = "en"
            load_result = ConfigLoader.load(sample_config_file)
            assert load_result.unified_config.translation.target_language == "en"
        finally:
            os.environ.pop("ASK_LLM_TRANSLATION_TARGET_LANGUAGE", None)

    def test_conflicting_env_overrides_warns_and_last_wins(self, sample_config_file):
        """P2.7: two env vars on the same key warn; the canonical one wins."""
        from unittest.mock import patch

        try:
            os.environ["ASK_LLM_TRANSLATION_THREADS"] = "3"
            os.environ["ASK_LLM_TRANSLATION_MAX_CONCURRENT_API_CALLS"] = "7"
            with patch("ask_llm.config.env.logger") as mock_logger:
                load_result = ConfigLoader.load(sample_config_file)
            # MAX_CONCURRENT_API_CALLS is later in ENV_TO_CONFIG order -> wins.
            assert load_result.unified_config.translation.max_concurrent_api_calls == 7
            # A conflict warning was emitted naming the winning var.
            warning_msgs = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            assert "Conflicting env overrides" in warning_msgs
            assert "ASK_LLM_TRANSLATION_MAX_CONCURRENT_API_CALLS" in warning_msgs
        finally:
            os.environ.pop("ASK_LLM_TRANSLATION_THREADS", None)
            os.environ.pop("ASK_LLM_TRANSLATION_MAX_CONCURRENT_API_CALLS", None)

    def test_single_env_override_does_not_warn_conflict(self, sample_config_file):
        """P2.7: a single env var on a shared key does not trigger the conflict warning."""
        from unittest.mock import patch

        try:
            os.environ["ASK_LLM_TRANSLATION_THREADS"] = "4"
            with patch("ask_llm.config.env.logger") as mock_logger:
                load_result = ConfigLoader.load(sample_config_file)
            assert load_result.unified_config.translation.max_concurrent_api_calls == 4
            warning_msgs = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            assert "Conflicting env overrides" not in warning_msgs
        finally:
            os.environ.pop("ASK_LLM_TRANSLATION_THREADS", None)


class TestConfigManager:
    """Test ConfigManager."""

    def test_init(self, unified_config):
        """Test initialization."""
        manager = ConfigManager(unified_config)

        assert manager.unified_config is unified_config
        assert manager.current_provider_name == "test"

    def test_unified_config_wiring(self, unified_config):
        """B12 regression (rewritten): ConfigManager exposes the single config
        object it was given — providers and rate-limit sections come from the
        same instance."""
        manager = ConfigManager(unified_config)
        assert manager.unified_config is unified_config
        assert manager.unified_config.rate_limits is not None
        assert manager.unified_config.providers is unified_config.providers

    def test_set_provider(self, unified_config):
        """Test setting provider."""
        # Create config with multiple providers
        config = UnifiedConfig(
            default_provider="provider1",
            default_model="model1",
            providers={
                "provider1": ProviderConfig(
                    api_provider="provider1",
                    api_key="key1",
                    api_base="https://api1.com",
                    models=["model1"],
                ),
                "provider2": ProviderConfig(
                    api_provider="provider2",
                    api_key="key2",
                    api_base="https://api2.com",
                    models=["model2"],
                ),
            },
        )

        manager = ConfigManager(config)
        manager.set_provider("provider2")

        assert manager.current_provider_name == "provider2"

    def test_set_invalid_provider(self, unified_config):
        """Test setting invalid provider raises error."""
        manager = ConfigManager(unified_config)

        with pytest.raises(ValueError):
            manager.set_provider("nonexistent")

    def test_get_provider_config(self, unified_config):
        """Test getting provider config."""
        manager = ConfigManager(unified_config)
        config = manager.get_provider_config()

        assert isinstance(config, ProviderConfig)
        assert config.api_provider == "test"

    def test_apply_overrides(self, unified_config):
        """Test applying CLI overrides."""
        manager = ConfigManager(unified_config)
        manager.apply_overrides(model="new-model", temperature=0.9)

        assert manager.get_model_override() == "new-model"
        config = manager.get_provider_config()
        assert config.api_temperature == 0.9

    def test_clear_overrides(self, unified_config):
        """Test clearing overrides."""
        manager = ConfigManager(unified_config)
        manager.apply_overrides(model="new-model")
        manager.clear_overrides()

        assert manager.get_model_override() is None
        assert manager.get_default_model() == "test-model"  # back to original

    def test_override_sources_tracking(self, unified_config):
        """Test that override provenance is recorded for transparency."""
        manager = ConfigManager(unified_config)
        manager.apply_overrides(model="new-model", temperature=0.9, api_key="secret")

        sources = manager.get_override_sources()
        assert sources["model"].startswith("CLI: new-model")
        assert sources["temperature"].startswith("CLI: 0.9")
        # api_key value must be masked in source label
        assert "secret" not in sources["api_key"]
        assert sources["api_key"].startswith("CLI: ***")

    def test_override_sources_custom_label(self, unified_config):
        """Test custom source label is recorded."""
        manager = ConfigManager(unified_config)
        manager.apply_overrides(model="env-model", source="ENV")

        sources = manager.get_override_sources()
        assert sources["model"] == "ENV: env-model"

    def test_set_provider_records_source(self, unified_config):
        """Test that provider switch records its source."""
        config = UnifiedConfig(
            default_provider="provider1",
            default_model="model1",
            providers={
                "provider1": ProviderConfig(
                    api_provider="provider1",
                    api_key="key1",
                    api_base="https://api1.com",
                    models=["model1"],
                ),
            },
        )
        manager = ConfigManager(config)
        manager.set_provider("provider1", source="CLI")

        sources = manager.get_override_sources()
        assert sources["provider"].startswith("CLI: provider1")

    def test_clear_overrides_clears_sources(self, unified_config):
        """Test that clearing overrides also clears sources."""
        manager = ConfigManager(unified_config)
        manager.apply_overrides(model="new-model")
        manager.clear_overrides()

        assert manager.get_override_sources() == {}

    def test_get_available_providers(self, unified_config):
        """Test getting available providers."""
        manager = ConfigManager(unified_config)
        providers = manager.get_available_providers()

        assert providers == ["test"]

    def test_get_available_models(self, unified_config):
        """Test getting available models."""
        manager = ConfigManager(unified_config)
        models = manager.get_available_models()

        assert "test-model" in models


def test_default_model_derived_from_default_provider():
    """M18/2.25: the global default_model falls back to the *default
    provider's* first model, not the first provider in dict order."""
    import yaml

    from ask_llm.config.loader import ConfigLoader

    data = yaml.safe_load(
        """
default_provider: local
providers:
  cloud:
    base_url: https://cloud.example.com/v1
    api_key: sk-test
    default_model: cloud-large
    models:
      - cloud-large
      - cloud-small
  local:
    base_url: http://localhost:11434/v1
    api_key: ollama
    default_model: local-model
    models:
      - local-model
"""
    )
    converted = ConfigLoader._convert_providers_format(data)
    assert converted["default_provider"] == "local"
    assert converted["default_model"] == "local-model"


class TestDefaultProviderResolution:
    """Fact-source refactor: no silent first-provider fallback anywhere."""

    @staticmethod
    def _bare_config_file(tmp_path):
        """A default_config.yml with no provider defaults of its own."""
        path = tmp_path / "default_config.yml"
        path.write_text(yaml.safe_dump({"general": {"stream_default": True}}))
        return path

    def _write_user_config(self, tmp_path, **kwargs):
        # The conftest HOME isolation points ~/.config at tmp_path, so write
        # the user config where load_user_config will actually find it.
        cfg_dir = tmp_path / ".config" / "ask_llm"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        path = cfg_dir / "config.yml"
        if kwargs:
            path.write_text(yaml.safe_dump(kwargs))
        return path

    def test_missing_default_provider_errors_listing_available(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.delenv("ASK_LLM_DEFAULT_PROVIDER", raising=False)
        self._write_user_config(tmp_path)
        cfg = self._bare_config_file(tmp_path)
        with pytest.raises(ValueError, match="Available providers: alpha"):
            ConfigLoader.load(cfg)

    def test_config_yaml_default_provider_adopted(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.delenv("ASK_LLM_DEFAULT_PROVIDER", raising=False)
        self._write_user_config(tmp_path, default_provider="alpha-sub")
        load_result = ConfigLoader.load(self._bare_config_file(tmp_path))
        assert load_result.unified_config.default_provider == "alpha-sub"
        assert "config.yml" in load_result.provenance["default_provider"]

    def test_default_instance_becomes_default_model(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.delenv("ASK_LLM_DEFAULT_PROVIDER", raising=False)
        monkeypatch.delenv("ASK_LLM_DEFAULT_MODEL", raising=False)
        self._write_user_config(
            tmp_path, default_provider="alpha", default_instance="alpha-max-default"
        )
        load_result = ConfigLoader.load(self._bare_config_file(tmp_path))
        assert load_result.unified_config.default_model == "alpha-max-default"

    def test_env_var_beats_config_yaml(self, monkeypatch, tmp_path):
        monkeypatch.delenv("ASK_LLM_DEFAULT_PROVIDER", raising=False)
        self._write_user_config(tmp_path, default_provider="alpha")
        monkeypatch.setenv("ASK_LLM_DEFAULT_PROVIDER", "alpha-sub")
        load_result = ConfigLoader.load(self._bare_config_file(tmp_path))
        assert load_result.unified_config.default_provider == "alpha-sub"

    def test_default_model_falls_back_to_first_model_with_info_log(
        self, monkeypatch, tmp_path
    ):
        from unittest.mock import patch

        monkeypatch.delenv("ASK_LLM_DEFAULT_PROVIDER", raising=False)
        monkeypatch.delenv("ASK_LLM_DEFAULT_MODEL", raising=False)
        self._write_user_config(tmp_path, default_provider="beta-local")
        cfg = self._bare_config_file(tmp_path)
        with patch("ask_llm.config.loader.logger") as mock_logger:
            load_result = ConfigLoader.load(cfg)
        assert load_result.unified_config.default_model == "beta-mini-default"
        info_msgs = " ".join(str(c) for c in mock_logger.info.call_args_list)
        assert "first model" in info_msgs
