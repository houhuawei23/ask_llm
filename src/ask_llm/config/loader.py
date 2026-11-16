"""Configuration loading orchestration.

Merge order (lowest → highest precedence):

  1. Package built-in ``default_config.yml`` (general settings base)
  2. API-Providers fact source (provider catalog; see ``config.fact_source``)
  3. User ``default_config.yml`` (general overrides; may also override a provider)
  4. ``~/.config/ask_llm/config.yml`` (``default_provider`` / ``default_instance``)
  5. ``ASK_LLM_*`` environment variables
  6. CLI args (applied by callers, never here)

There is no silent "first provider wins" fallback: a missing default provider
is an error listing the available ones. See ``config.user_config`` for the
tiny defaults file and ``config.fact_source`` for the catalog reader.
"""

from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from ask_llm.config.env import _apply_env_overrides, resolve_env_vars
from ask_llm.config.fact_source import load_catalog, resolve_providers_dir
from ask_llm.config.merge import _deep_merge, record_leaves
from ask_llm.config.unified_config import UnifiedConfig
from ask_llm.config.user_config import load_user_config


class LoadResult:
    """Result of loading default_config.yml (the unified config) + metadata."""

    def __init__(
        self,
        unified_config: UnifiedConfig,
        config_path: Path,
        provenance: dict[str, str] | None = None,
    ):
        self.unified_config = unified_config
        self.config_path = config_path
        # Per-leaf dotted key -> source label (file path or "env:<VAR>") naming
        # the layer that supplied the final value. See config/merge.record_leaves.
        self.provenance: dict[str, str] = provenance or {}


class ConfigLoader:
    """Load and parse default_config.yml."""

    DEFAULT_CONFIG_FILENAME = "default_config.yml"

    @classmethod
    def _candidate_config_paths(cls) -> list[Path]:
        """Search candidates with ``Path.home()`` resolved *at call time*.

        ``DEFAULT_CONFIG_PATHS`` freezes ``Path.home()`` at import time, so
        tests that monkeypatch ``HOME`` (conftest isolation) would still see
        the developer's real ``~/.config/ask_llm/default_config.yml`` here.
        """
        return [
            Path(cls.DEFAULT_CONFIG_FILENAME),
            Path.home() / ".config" / "ask_llm" / cls.DEFAULT_CONFIG_FILENAME,
            Path("/etc/ask_llm") / cls.DEFAULT_CONFIG_FILENAME,
        ]

    @classmethod
    def _get_package_config_path(cls) -> Path:
        """Get path to built-in default config in package."""
        return Path(__file__).parent / cls.DEFAULT_CONFIG_FILENAME

    @classmethod
    def _load_yaml(cls, path: Path) -> dict[str, Any]:
        """Load and parse a YAML config file. Resolves ${VAR} references."""
        if path.suffix not in (".yml", ".yaml"):
            raise ValueError(
                f"Unsupported config file format: {path.suffix}. "
                f"Only YAML (.yml, .yaml) files are supported."
            )
        try:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if not data:
                    data = {}
                resolved = resolve_env_vars(data)
                if not isinstance(resolved, dict):
                    # M17/2.25: a list/scalar YAML root used to be silently
                    # coerced to {} — the whole user config layer vanished
                    # with no hint. Warn loudly instead.
                    logger.warning(
                        f"Config file {path} does not contain a YAML mapping "
                        f"(got {type(resolved).__name__}); its contents were ignored."
                    )
                    resolved = {}
                return resolved
        except yaml.YAMLError as e:
            raise ValueError(
                f"Invalid YAML in config file: {e}\nPlease check the syntax of {path}"
            ) from e
        except Exception as e:
            raise OSError(f"Failed to read config file: {e}") from e

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> LoadResult:
        """
        Load the unified config (general settings + provider catalog).

        default_config.yml search order: --config > ./default_config.yml >
        ~/.config/ask_llm/ > /etc/ask_llm/ > package built-in. Provider data
        comes from the API-Providers fact source (``config.fact_source``);
        merge precedence is documented in the module docstring.

        Args:
            config_path: Path to configuration file. If None, searches default paths.

        Returns:
            LoadResult with the unified config and metadata

        Raises:
            FileNotFoundError: If config file not found
            ValueError: If config is invalid or missing required fields
        """
        pkg_path = cls._get_package_config_path()
        user_path = cls._resolve_config_path(config_path)

        if not user_path.exists():
            cls._raise_config_not_found()

        # 1. Load package default as base
        if not pkg_path.exists():
            raise FileNotFoundError(
                f"Package default config not found at {pkg_path}. Reinstall the ask-llm package."
            )
        base_data = cls._load_yaml(pkg_path)

        # Provenance: record layers from lowest to highest precedence so the
        # last label written for each leaf names the layer that actually won.
        provenance: dict[str, str] = {}
        record_leaves(base_data, f"package default ({pkg_path})", provenance)

        # 2. The tiny user config (default_provider/default_instance) is read
        #    first because its providers_dir participates in catalog resolution.
        user_cfg = load_user_config()

        # 3. Merge the fact-source catalog under everything: it fills in
        #    providers but does not override anything a user config declares.
        #    use_cache=True shares the parse with the no-arg load_catalog()
        #    calls from keyless checks / deepseek gates / pricing later in the
        #    same process (otherwise every command parses the tree twice).
        try:
            catalog_dir = resolve_providers_dir(user_cfg)
            catalog = load_catalog(catalog_dir, use_cache=True)
        except FileNotFoundError as e:
            raise FileNotFoundError(str(e)) from e
        data = base_data
        if catalog.providers:
            catalog_data = {"providers": catalog.providers}
            data = _deep_merge(catalog_data, data)
            record_leaves(catalog_data, f"fact source ({catalog.source_dir})", provenance)
            total_models = sum(len(p.get("models") or []) for p in catalog.providers.values())
            logger.info(
                f"Provider catalog loaded from fact source: {catalog.source_dir} "
                f"({len(catalog.providers)} providers, {total_models} models)"
            )
        else:
            logger.warning(f"Fact source at {catalog.source_dir} contains no ask-llm providers")

        # 4. Merge user config over the catalog-merged base (if different)
        if user_path != pkg_path:
            logger.debug(f"Loading user config from: {user_path}")
            user_data = cls._load_yaml(user_path)
            data = _deep_merge(data, user_data)
            record_leaves(user_data, str(user_path), provenance)

        # 5. config.yml defaults sit below ASK_LLM_* env vars (applied next).
        if user_cfg.default_provider:
            data["default_provider"] = user_cfg.default_provider
            provenance["default_provider"] = f"config.yml ({user_cfg.path})"
            logger.info(f"default_provider '{user_cfg.default_provider}' from config.yml")
        if user_cfg.default_instance:
            data["default_model"] = user_cfg.default_instance
            provenance["default_model"] = f"config.yml ({user_cfg.path})"
            logger.info(f"default_instance '{user_cfg.default_instance}' from config.yml")

        # 6. Apply environment variable overrides
        data = _apply_env_overrides(data, provenance)

        # 7. Validate required sections
        if "providers" not in data:
            raise ValueError(
                "No providers found. The API-Providers fact source is empty or "
                "unreadable.\n\n"
                "  1. Check the fact source dir (set ASK_LLM_PROVIDERS_DIR or\n"
                "     config.yml providers_dir to override),\n"
                "  2. Or use --config /path/to/default_config.yml with inline providers"
            )

        if not isinstance(data["providers"], dict):
            raise ValueError("'providers' must be a dictionary")

        if not data["providers"]:
            raise ValueError(
                "Config must contain at least one provider.\n\n"
                "  1. Check the API-Providers fact source (ASK_LLM_PROVIDERS_DIR\n"
                "     or config.yml providers_dir points at its providers/ dir), or\n"
                "  2. Add a provider to your default_config.yml"
            )

        # Convert providers to canonical (api_*) shape, then validate everything
        # into a single UnifiedConfig in one pass.
        provider_data = cls._convert_providers_format(data)
        merged_data = {**data, **provider_data}

        cls._warn_or_reject_unknown_sections(merged_data)

        try:
            unified_config = UnifiedConfig.model_validate(merged_data)
        except Exception as e:
            raise ValueError(
                f"Invalid configuration: {e}\n"
                f"Please check providers.api_key (use ${{ENV_VAR}} for env vars) "
                "and providers.base_url in your config"
            ) from e

        if not unified_config.providers:
            raise ValueError(
                "No providers configured. Check the API-Providers fact source "
                "(ASK_LLM_PROVIDERS_DIR or config.yml providers_dir), or add a "
                "provider to your default_config.yml."
            )

        logger.info(f"Configuration loaded successfully from: {user_path}")
        return LoadResult(
            unified_config=unified_config,
            config_path=user_path,
            provenance=provenance,
        )

    @classmethod
    def _raise_config_not_found(cls) -> None:
        """Raise FileNotFoundError with helpful guidance."""
        searched = [str(p) for p in cls._candidate_config_paths()]
        pkg_path = cls._get_package_config_path()
        if pkg_path.exists():
            searched.append(str(pkg_path))
        raise FileNotFoundError(
            "Configuration file not found.\n\n"
            "Searched paths:\n  " + "\n  ".join(searched) + "\n\n"
            "Please create default_config.yml:\n"
            "  1. Run 'ask-llm config init' to generate a template in ~/.config/ask_llm/\n"
            "  2. Or copy from docs/default_config.example.yml in the project\n"
            "  3. Or use --config /path/to/default_config.yml to specify location"
        )

    @classmethod
    def _resolve_config_path(cls, config_path: str | Path | None = None) -> Path:
        """Resolve configuration file path."""
        if config_path:
            # Audit 4.8: expanduser aligns --config with the diagnose/paper
            # commands ('~/cfg/default_config.yml' quoted in shell).
            return Path(config_path).expanduser()

        for path in cls._candidate_config_paths():
            if path.exists():
                logger.debug(f"Found config at: {path}")
                return path

        # Fallback to package built-in
        pkg_path = cls._get_package_config_path()
        if pkg_path.exists():
            logger.debug(f"Using package default config: {pkg_path}")
            return pkg_path

        return Path(cls.DEFAULT_CONFIG_FILENAME)

    @classmethod
    def _convert_providers_format(cls, data: dict[str, Any]) -> dict[str, Any]:
        """
        Convert providers section to canonical (api_*) shape.

        Supports models as list of dicts {"name": "..."} or list of strings.
        """
        if "providers" not in data:
            return data

        providers = data["providers"]
        if not isinstance(providers, dict):
            return data

        default_provider = data.get("default_provider")
        default_model = data.get("default_model")

        converted_providers = {}
        for name, provider_config in providers.items():
            if not isinstance(provider_config, dict):
                continue

            base_url = provider_config.get("base_url", "")
            if not base_url:
                raise ValueError(
                    f"Provider '{name}' has no base_url configured. Fix the "
                    f"fact source entry or set base_url in your default_config.yml."
                )

            converted_config = {
                "api_provider": name,
                "api_key": provider_config.get("api_key") or "",
                "api_base": base_url,
            }

            models = provider_config.get("models", [])
            provider_default_model = provider_config.get("default_model")
            model_options = dict(provider_config.get("model_options") or {})

            if models:
                model_names = []
                for model in models:
                    if isinstance(model, dict):
                        model_name = model.get("name")
                        if model_name:
                            model_names.append(model_name)
                            option: dict[str, Any] = {}
                            if model.get("api_model"):
                                option["api_model"] = model["api_model"]
                            if isinstance(model.get("request"), dict):
                                option["request"] = model["request"]
                            if option:
                                model_options[model_name] = option
                    elif isinstance(model, str):
                        model_names.append(model)

                if provider_default_model and provider_default_model in model_names:
                    model_names.remove(provider_default_model)
                    model_names.insert(0, provider_default_model)

                converted_config["models"] = model_names
            elif provider_default_model:
                converted_config["models"] = [provider_default_model]
            else:
                converted_config["models"] = []
            if model_options:
                converted_config["model_options"] = model_options

            if "api_temperature" in provider_config:
                converted_config["api_temperature"] = provider_config["api_temperature"]
            if "api_top_p" in provider_config:
                converted_config["api_top_p"] = provider_config["api_top_p"]
            if "max_tokens" in provider_config:
                converted_config["max_tokens"] = provider_config["max_tokens"]
            if "timeout" in provider_config:
                converted_config["timeout"] = provider_config["timeout"]

            converted_providers[name] = converted_config

        # No silent "first provider wins": an absent default is fatal and names
        # every way to set one. (This is what used to pick 'aliyun' — the first
        # alphabetically-sorted key of a generated providers.yml — behind the
        # user's back.)
        if not default_provider:
            available = ", ".join(sorted(converted_providers))
            raise ValueError(
                "No default_provider configured. Set default_provider in "
                "~/.config/ask_llm/config.yml, pass --provider, or export "
                f"ASK_LLM_DEFAULT_PROVIDER. Available providers: {available}"
            )
        if default_provider not in converted_providers:
            available = ", ".join(sorted(converted_providers))
            raise ValueError(
                f"Default provider '{default_provider}' not found. Available providers: {available}"
            )

        # M18/2.25: the global default_model derives from the *default
        # provider's* first model (ask-llm model == fact-source instance id).
        if not default_model and default_provider:
            dp_models = converted_providers.get(default_provider, {}).get("models") or []
            if dp_models:
                default_model = dp_models[0]
                logger.info(
                    f"default_instance not set; using '{default_model}' "
                    f"(first model of provider '{default_provider}')"
                )

        return {
            "default_provider": default_provider,
            "default_model": default_model,
            "providers": converted_providers,
        }

    @staticmethod
    def _warn_or_reject_unknown_sections(merged_data: dict) -> None:
        """Fail fast on unknown top-level config sections (A5, conservative scope).

        Nested sections are left to Pydantic's default ignore: provider data is
        merged from several sources and may legitimately carry extra keys.
        """
        known = set(UnifiedConfig.model_fields.keys())
        unknown = set(merged_data.keys()) - known
        if unknown:
            raise ValueError(
                f"Unknown top-level config section(s): {', '.join(sorted(unknown))}. "
                f"Valid sections: {', '.join(sorted(known))}. "
                "Fix the typo or remove the section from default_config.yml."
            )
