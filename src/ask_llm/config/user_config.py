"""Tiny user-level defaults file (``~/.config/ask_llm/config.yml``).

This is the *only* user config for provider selection. It carries no
credentials and no provider runtime data — those come from the API-Providers
fact source (see :mod:`ask_llm.config.fact_source`). Keys:

- ``default_provider``: provider directory name in the fact source
- ``default_instance``: instance id == ask-llm "model" (instances/*.yml whose
  ``targets`` include ``ask-llm``)
- ``providers_dir``: optional fact-source override (env
  ``ASK_LLM_PROVIDERS_DIR`` wins over this)

Deliberately plain ``yaml.safe_load`` — no ``${VAR}`` expansion, no merging.
A missing file is fine (empty defaults); unknown keys warn instead of failing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

KNOWN_KEYS = frozenset({"default_provider", "default_instance", "providers_dir"})


def default_user_config_path() -> Path:
    """``~/.config/ask_llm/config.yml``, resolved dynamically (HOME-honoring)."""
    return Path.home() / ".config" / "ask_llm" / "config.yml"


@dataclass(frozen=True)
class UserConfig:
    """Parsed config.yml; all fields ``None`` when unset or the file is absent."""

    path: Path | None
    default_provider: str | None
    default_instance: str | None
    providers_dir: str | None


def load_user_config(path: str | Path | None = None) -> UserConfig:
    """Load the tiny user config; a missing file yields empty defaults."""
    cfg_path = Path(path).expanduser() if path else default_user_config_path()
    if not cfg_path.is_file():
        logger.debug(f"User config not found at {cfg_path}; using empty defaults")
        return UserConfig(
            path=None, default_provider=None, default_instance=None, providers_dir=None
        )

    try:
        data: Any = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        logger.warning(f"Could not read user config {cfg_path}: {e}; ignoring it")
        return UserConfig(
            path=cfg_path, default_provider=None, default_instance=None, providers_dir=None
        )

    if not isinstance(data, dict):
        logger.warning(f"User config {cfg_path} is not a YAML mapping; ignoring it")
        return UserConfig(
            path=cfg_path, default_provider=None, default_instance=None, providers_dir=None
        )

    unknown = set(data) - KNOWN_KEYS
    if unknown:
        logger.warning(
            f"Unknown key(s) in user config {cfg_path}: {', '.join(sorted(unknown))}. "
            f"Valid keys: {', '.join(sorted(KNOWN_KEYS))}"
        )

    def _get_str(key: str) -> str | None:
        value = data.get(key)
        return str(value) if isinstance(value, str) and value.strip() else None

    return UserConfig(
        path=cfg_path,
        default_provider=_get_str("default_provider"),
        default_instance=_get_str("default_instance"),
        providers_dir=_get_str("providers_dir"),
    )
