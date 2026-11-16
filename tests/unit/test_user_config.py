"""Tests for the tiny user config (config/user_config.py)."""

import yaml

from ask_llm.config.user_config import load_user_config


class TestLoadUserConfig:
    def test_missing_file_yields_empty_defaults(self, tmp_path):
        cfg = load_user_config(tmp_path / "absent.yml")
        assert cfg.path is None
        assert cfg.default_provider is None
        assert cfg.default_instance is None
        assert cfg.providers_dir is None

    def test_full_file(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            "default_provider: deepseek\n"
            "default_instance: deepseek-flash-no-thinking\n"
            "providers_dir: /tmp/providers\n"
        )
        cfg = load_user_config(path)
        assert cfg.path == path
        assert cfg.default_provider == "deepseek"
        assert cfg.default_instance == "deepseek-flash-no-thinking"
        assert cfg.providers_dir == "/tmp/providers"

    def test_non_mapping_root_warns_and_ignores(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("- just\n- a list\n")
        cfg = load_user_config(path)
        assert cfg.path == path
        assert cfg.default_provider is None

    def test_invalid_yaml_warns_and_ignores(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("default_provider: [unclosed")
        cfg = load_user_config(path)
        assert cfg.default_provider is None

    def test_blank_values_treated_as_unset(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("default_provider: '  '\n", encoding="utf-8")
        assert load_user_config(path).default_provider is None

    def test_default_path_follows_home(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        cfg_dir = tmp_path / ".config" / "ask_llm"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "config.yml").write_text("default_provider: from-home\n")
        assert load_user_config().default_provider == "from-home"

    def test_explicit_path_beats_home(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        explicit = tmp_path / "other.yml"
        explicit.write_text("default_provider: explicit\n")
        assert load_user_config(explicit).default_provider == "explicit"
