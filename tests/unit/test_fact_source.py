"""Tests for the API-Providers fact-source reader (config/fact_source.py)."""

import pytest
from pydantic import SecretStr

from ask_llm.config.fact_source import (
    Catalog,
    clear_catalog_cache,
    keyless_provider_names,
    load_catalog,
    resolve_providers_dir,
)
from tests.conftest import FAKE_PROVIDERS_DIR


@pytest.fixture
def catalog():
    return load_catalog(FAKE_PROVIDERS_DIR)


class TestProviderFiltering:
    def test_only_llm_providers_with_openai_protocol(self, catalog):
        assert set(catalog.providers) == {"alpha", "alpha-sub", "beta-local"}

    def test_document_type_filtered_out(self, catalog):
        assert "gamma-docs" not in catalog.providers

    def test_entry_shape(self, catalog):
        entry = catalog.providers["alpha"]
        assert entry["base_url"] == "https://api.alpha.example.com/v1"
        assert entry["api_key"].get_secret_value() == "${ALPHA_API_KEY}"
        assert entry["timeout"] == 120.0

    def test_api_key_is_secretstr_and_masked_in_repr(self, catalog):
        entry = catalog.providers["alpha"]
        assert isinstance(entry["api_key"], SecretStr)
        assert "${ALPHA_API_KEY}" not in repr(entry)
        assert "${ALPHA_API_KEY}" not in str(entry)


class TestCredentialGrouping:
    def test_non_default_credential_gets_suffixed_entry(self, catalog):
        assert catalog.providers["alpha-sub"]["api_key"].get_secret_value() == "${ALPHA_SUB_KEY}"

    def test_default_credential_uses_provider_id(self, catalog):
        assert "alpha" in catalog.providers

    def test_entries_differ_only_in_api_key(self, catalog):
        # Instances no longer carry the credentials dimension: every entry of
        # a provider exposes the same model list; the key is call-time choice.
        for key in ("base_url", "default_model", "timeout", "models"):
            assert catalog.providers["alpha-sub"][key] == catalog.providers["alpha"][key]


class TestInstanceSelection:
    def test_ask_llm_chat_completions_instances_become_models(self, catalog):
        assert catalog.providers["alpha"]["models"][0]["name"] == "alpha-max-default"

    def test_pipeline_target_filtered(self, catalog):
        names = [m["name"] for m in catalog.providers["alpha"]["models"]]
        assert "alpha-mini-pipeline" not in names

    def test_non_chat_completions_api_filtered(self, catalog):
        names = [m["name"] for m in catalog.providers["alpha"]["models"]]
        assert "alpha-max-messages" not in names


class TestDefaultModel:
    def test_prefers_instance_with_default_target(self, catalog):
        assert catalog.providers["alpha"]["default_model"] == "alpha-max-default"

    def test_falls_back_to_first_model_without_default_target(self, catalog):
        # beta-local has no instance with the "default" target.
        assert catalog.providers["beta-local"]["default_model"] == "beta-mini-default"


class TestModelEntryFlattening:
    def test_api_model_and_request(self, catalog):
        model = catalog.providers["alpha"]["models"][0]
        assert model["api_model"] == "alpha-max"
        # request.model and the `messages` placeholder are stripped
        assert model["request"] == {"thinking": {"type": "disabled"}, "max_tokens": 4096}

    def test_card_derived_fields(self, catalog):
        model = catalog.providers["alpha"]["models"][0]
        assert model["context_length"] == 131072
        assert model["max_output"] == {"default": 8192, "maximum": 32768}

    def test_capabilities_json_output_default_true_for_cardless_capability(self, catalog):
        model = catalog.providers["beta-local"]["models"][0]
        assert model["functions"] == {"json_output": True}

    def test_periods_pricing_takes_off_peak_with_cache_miss_fallback(self, catalog):
        model = catalog.providers["alpha"]["models"][0]
        assert model["pricing_per_million_tokens"] == {
            "input": 2.0,  # input_cache_miss wins over input
            "input_cache_hit": 0.2,
            "output": 4.0,
        }

    def test_flat_pricing_passthrough(self, catalog):
        model = next(
            m for m in catalog.providers["alpha-sub"]["models"]
            if m["name"] == "alpha-mini-sub"
        )
        assert model["pricing_per_million_tokens"] == {
            "input": 0.5,
            "input_cache_hit": 0.05,
            "output": 1.5,
        }

    def test_pricing_currency(self, catalog):
        model = catalog.providers["alpha"]["models"][0]
        assert model["pricing_currency"] == "CNY"

    def test_cardless_pricing_omitted(self, catalog):
        model = catalog.providers["beta-local"]["models"][0]
        assert "pricing_per_million_tokens" not in model
        assert "pricing_currency" not in model


class TestKeyless:
    def test_no_auth_provider_is_keyless(self, catalog):
        assert "beta-local" in catalog.keyless
        assert catalog.providers["beta-local"]["api_key"].get_secret_value() == ""

    def test_keyless_provider_names_accessor(self):
        assert "beta-local" in keyless_provider_names()


class TestPathResolution:
    def test_env_var_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ASK_LLM_PROVIDERS_DIR", str(tmp_path))
        assert resolve_providers_dir() == tmp_path

    def test_explicit_env_dir_must_exist(self, monkeypatch):
        # An explicitly configured dir that is missing is an error — no
        # silent fallback to the built-in default (which exists on dev
        # machines and would hide the mistake).
        monkeypatch.setenv("ASK_LLM_PROVIDERS_DIR", "/nonexistent/a")
        with pytest.raises(FileNotFoundError, match="/nonexistent/a"):
            resolve_providers_dir()

    def test_explicit_config_dir_must_exist(self, monkeypatch):
        from ask_llm.config import user_config as uc

        monkeypatch.delenv("ASK_LLM_PROVIDERS_DIR", raising=False)
        cfg = uc.UserConfig(
            path=None,
            default_provider=None,
            default_instance=None,
            providers_dir="/nonexistent/b",
        )
        with pytest.raises(FileNotFoundError, match="/nonexistent/b"):
            resolve_providers_dir(cfg)

    def test_default_used_when_nothing_configured(self, monkeypatch):
        from ask_llm.config import fact_source as fs

        monkeypatch.delenv("ASK_LLM_PROVIDERS_DIR", raising=False)
        real_default = fs.DEFAULT_PROVIDERS_DIR
        monkeypatch.setattr(fs, "DEFAULT_PROVIDERS_DIR", real_default)
        assert resolve_providers_dir() == real_default

    def test_missing_default_raises(self, monkeypatch, tmp_path):
        from ask_llm.config import fact_source as fs

        monkeypatch.delenv("ASK_LLM_PROVIDERS_DIR", raising=False)
        monkeypatch.setattr(fs, "DEFAULT_PROVIDERS_DIR", tmp_path / "absent")
        with pytest.raises(FileNotFoundError, match="ASK_LLM_PROVIDERS_DIR"):
            resolve_providers_dir()


class TestExplicitDirAndCache:
    def test_explicit_dir_bypasses_cache(self, tmp_path):
        empty = load_catalog(tmp_path)
        assert empty.providers == {}

    def test_cache_invalidation_on_tree_change(self, monkeypatch, tmp_path):
        import shutil

        work = tmp_path / "providers"
        shutil.copytree(FAKE_PROVIDERS_DIR, work)
        monkeypatch.setenv("ASK_LLM_PROVIDERS_DIR", str(work))
        clear_catalog_cache()
        assert "delta" not in load_catalog().providers

        # A new provider dir lands on disk → the tree-mtime cache key changes
        # and the next cached load sees it, no explicit clear needed.
        delta = work / "delta"
        (delta / "instances").mkdir(parents=True)
        (delta / "provider.yml").write_text(
            "id: delta\ntype: llm\nprotocols:\n  openai:\n    base_url: https://delta\n"
            "credentials:\n  default:\n    key_env: DELTA_KEY\n"
            "default_model: delta-x\n"
        )
        (delta / "instances" / "delta-x-default.yml").write_text(
            "meta:\n  id: delta-x-default\n  api: chat-completions\n  targets: [ask-llm, default]\n"
            "request:\n  model: delta-x\n"
        )
        assert "delta" in load_catalog().providers

    def test_catalog_frozen_shape(self, catalog):
        assert isinstance(catalog, Catalog)
        assert catalog.source_dir == FAKE_PROVIDERS_DIR


class TestLegacyEnvVar:
    def test_missing_explicit_dir_error_mentions_unset_escape(self, monkeypatch):
        from ask_llm.config import fact_source as fs

        monkeypatch.setenv("ASK_LLM_PROVIDERS_DIR", "/nonexistent/a")
        err = None
        try:
            resolve_providers_dir()
        except FileNotFoundError as e:
            err = str(e)
        assert "/nonexistent/a" in err
        assert "unset" in err
