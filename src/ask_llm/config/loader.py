"""Configuration loading orchestration.

Parameter priority: CLI args > environment variables > user config > package default.

Provider configuration priority:
  1. default_config.yml (user layer) — providers defined here override everything
  2. providers.yml (provider specs) — auto-loaded as fallback for provider base_url/api_key/models
  3. Package built-in default_config.yml — general defaults only, no built-in providers

Supporting modules:
  - ``ask_llm.config.env`` — ``${VAR}`` expansion and ``ASK_LLM_*`` overrides
  - ``ask_llm.config.merge`` — layered deep-merge
  - ``ask_llm.config.providers_catalog`` — ``providers.yml`` runtime extraction
"""

from pathlib import Path
from typing import Any, ClassVar

import yaml
from loguru import logger

from ask_llm.config.env import _apply_env_overrides, resolve_env_vars
from ask_llm.config.merge import _deep_merge, record_leaves
from ask_llm.config.providers_catalog import (
    _load_providers_yml,
    load_first_providers_yml,
    runtime_providers_yml_paths,
)
from ask_llm.config.unified_config import UnifiedConfig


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
    DEFAULT_CONFIG_PATHS: ClassVar[list[Path]] = [
        Path(DEFAULT_CONFIG_FILENAME),
        Path.home() / ".config" / "ask_llm" / DEFAULT_CONFIG_FILENAME,
        Path("/etc/ask_llm") / DEFAULT_CONFIG_FILENAME,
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
        Load configuration from default_config.yml.

        Search order: --config > ./default_config.yml > ~/.config/ask_llm/ >
        /etc/ask_llm/ > package built-in.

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

        # 2. Merge user config over base (if user config is different from package)
        if user_path != pkg_path:
            logger.debug(f"Loading user config from: {user_path}")
            user_data = cls._load_yaml(user_path)
            data = _deep_merge(base_data, user_data)
        else:
            data = base_data

        # 3. Merge providers.yml as fallback for provider runtime config.
        #    Priority: default_config.yml (user) > providers.yml > package built-in.
        providers_yml_data, providers_yml_path = _load_providers_yml()
        if providers_yml_data:
            # providers.yml fills in missing providers but does NOT override
            # providers already defined in default_config.yml.
            data = _deep_merge(providers_yml_data, data)
            record_leaves(providers_yml_data, f"providers.yml ({providers_yml_path})", provenance)
            # The search order (env > ~/.config > packaged) means a stale user
            # copy can silently shadow the repo/packaged catalog — and its
            # default_model decides which model runs. The pricing line logs a
            # DIFFERENT path (its search still includes cwd), so without this
            # line users cannot tell which file actually drives provider/model
            # resolution.
            logger.info(
                f"Provider runtime config (providers.yml) loaded from: {providers_yml_path}"
            )
        if user_path != pkg_path:
            record_leaves(user_data, str(user_path), provenance)

        # 4. Apply environment variable overrides
        data = _apply_env_overrides(data, provenance)

        # 5. Validate required sections
        if "providers" not in data:
            raise ValueError(
                "Config must contain 'providers' key. "
                "Please add provider configuration.\n\n"
                "  1. Run 'ask-llm config init' to generate a template in ~/.config/ask_llm/\n"
                "  2. Or use --config /path/to/default_config.yml to specify location"
            )

        if not isinstance(data["providers"], dict):
            raise ValueError("'providers' must be a dictionary")

        if not data["providers"]:
            raise ValueError(
                "Config must contain at least one provider.\n\n"
                "  1. Add providers to providers.yml in your project root, or\n"
                "  2. Add providers to your default_config.yml, or\n"
                "  3. Run 'ask-llm config init' to generate a template"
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
                "No providers configured. Add at least one provider to "
                "providers.yml or default_config.yml, or run 'ask-llm config init'."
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
        searched = [str(p) for p in cls.DEFAULT_CONFIG_PATHS]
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

        for path in cls.DEFAULT_CONFIG_PATHS:
            if path.exists():
                logger.debug(f"Found config at: {path}")
                return path

        # Fallback to package built-in
        pkg_path = cls._get_package_config_path()
        if pkg_path.exists():
            logger.debug(f"Using package default config: {pkg_path}")
            return pkg_path

        return cls.DEFAULT_CONFIG_PATHS[0]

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
                # providers.yml runtime catalog fallback (env override, user
                # config dir, packaged copy — never cwd). Inlined here so the
                # config layer does not depend on the engine seam (utils → core).
                try:
                    catalog, _src = load_first_providers_yml(paths=runtime_providers_yml_paths())
                except Exception as e:
                    logger.warning(
                        f"providers.yml catalog unavailable ({e}); no base_url fallback data."
                    )
                    catalog = {}
                catalog_data: dict = catalog or {}
                if name in catalog_data.get("providers", {}):
                    base_url = catalog_data["providers"][name].get("base_url", "")

            if not base_url:
                raise ValueError(
                    f"Provider '{name}' has no base_url configured and it cannot be resolved "
                    f"from providers.yml. Please set base_url for provider '{name}' in your config."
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

            if not default_provider:
                default_provider = name

            if "api_temperature" in provider_config:
                converted_config["api_temperature"] = provider_config["api_temperature"]
            if "api_top_p" in provider_config:
                converted_config["api_top_p"] = provider_config["api_top_p"]
            if "max_tokens" in provider_config:
                converted_config["max_tokens"] = provider_config["max_tokens"]
            if "timeout" in provider_config:
                converted_config["timeout"] = provider_config["timeout"]

            converted_providers[name] = converted_config

        # M18/2.25: the global default_model now derives from the *default
        # provider*, not whichever provider dict iteration happened to visit
        # first (an `ollama` user with no explicit default_model used to get
        # a deepseek model name as the last-resort fallback).
        if not default_model and default_provider:
            dp_models = converted_providers.get(default_provider, {}).get("models") or []
            if dp_models:
                default_model = dp_models[0]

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
