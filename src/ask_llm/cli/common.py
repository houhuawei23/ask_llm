"""Shared CLI helpers (config init).

Config-init is the only remaining shared CLI helper; path-resolution lives in
``ask_llm.translation.path_resolver`` and translation paths flow through the
service layer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import typer

from ask_llm.cli.session import (
    LoadResult,
    gate_api_key_or_exit,
    load_cli_session,
    resolve_and_prepare,
)
from ask_llm.config.manager import ConfigManager
from ask_llm.config.user_config import default_user_config_path
from ask_llm.utils.api_key_gate import (
    UnresolvedAPIKeyError,  # noqa: F401  (re-exported for callers)
)
from ask_llm.utils.console import console


def _config_init(output_path: str | None = None, *, yes: bool = False) -> None:
    """Generate default_config.yml and config.yml templates.

    Provider data comes from the API-Providers fact source, so init only
    writes the general-settings overlay plus the tiny defaults file.

    ``yes`` (L12/2.25) overwrites existing files without prompting, so
    scripts and non-interactive environments don't die on typer's Abort.
    """
    pkg_dir = Path(__file__).resolve().parent.parent / "config"
    pkg_config = pkg_dir / "default_config.yml"
    if not pkg_config.exists():
        console.print_error("Package default config not found")
        raise typer.Exit(1)

    if output_path:
        dest = Path(output_path)
    else:
        dest = Path.home() / ".config" / "ask_llm" / "default_config.yml"

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        console.print_warning(f"File exists: {dest}")
        if not yes and not typer.confirm("Overwrite?"):
            raise typer.Exit(0)

    try:
        content = pkg_config.read_text(encoding="utf-8")
        dest.write_text(content, encoding="utf-8")
        console.print_success(f"Configuration template written to: {dest}")
    except Exception as e:
        console.print_error(f"Failed to write config: {e}")
        raise typer.Exit(1) from e

    user_cfg = default_user_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    if user_cfg.exists() and not yes:
        console.print_warning(f"File exists: {user_cfg} (keeping it)")
        return
    try:
        user_cfg.write_text(_USER_CONFIG_TEMPLATE, encoding="utf-8")
        console.print_success(f"User config template written to: {user_cfg}")
        console.print(
            "Provider/model data comes from the API-Providers fact source; "
            "set API keys as environment variables (see docs/config.example.yml)."
        )
    except Exception as e:
        console.print_error(f"Failed to write user config: {e}")
        raise typer.Exit(1) from e


_USER_CONFIG_TEMPLATE = """\
# ask-llm user config — defaults for provider/model selection.
# CLI --provider/--model and ASK_LLM_DEFAULT_PROVIDER/ASK_LLM_DEFAULT_MODEL
# take precedence over this file.
default_provider: deepseek
default_instance: deepseek-flash-no-thinking
# providers_dir: /path/to/API-Providers/providers   # optional override
"""


def load_pricing_with_hint(
    explicit_path: str | Path | None = None,
) -> tuple[dict, Path | None]:
    """Load fact-source pricing and print the standard CLI hint (P4.4).

    Single home for the previously byte-identical 6-line pricing block in
    the batch/trans/paper commands.

    Returns:
        Tuple of (pricing_map, pricing_source_path_or_None).
    """
    from ask_llm.utils.pricing import load_providers_pricing

    pricing_map, pricing_source = load_providers_pricing(explicit_path)
    if pricing_source:
        console.print_info(f"API pricing loaded from fact source: {pricing_source}")
    else:
        console.print_info(
            "No pricing found in the fact source; token counts will still be shown, "
            "cost estimate unavailable"
        )
    return pricing_map, pricing_source


def bootstrap_command(
    config_path: str | Path | None = None,
    *,
    pricing_path: str | Path | None = None,
) -> tuple[LoadResult, ConfigManager, dict, Path | None]:
    """One-call CLI bootstrap (P4.4).

    Composes :func:`load_cli_session` + :func:`load_pricing_with_hint` into the
    standard command preamble shared by trans/paper (and future commands).
    Provider/model resolution is NOT included: callers follow up with
    :func:`resolve_and_prepare` once the command-specific effective temperature
    (CLI flag or command config section) is known, then :func:`gate_api_key_or_exit`.

    Returns:
        ``(load_result, config_manager, pricing_map, pricing_source)``.
    """
    load_result, config_manager = load_cli_session(config_path)
    pricing_map, pricing_source = load_pricing_with_hint(pricing_path)
    return load_result, config_manager, pricing_map, pricing_source


@dataclass(frozen=True)
class CommandPrelude:
    """Everything a paid command needs after its standard preamble.

    One object instead of a 6-tuple: call sites unpack by name and new
    fields (pricing, ...) can be added without touching every command.
    """

    load_result: LoadResult
    config_manager: ConfigManager
    provider: str
    model: str
    pricing_map: dict
    pricing_source: Path | None


def paid_command_prelude(
    config_path: str | Path | None,
    *,
    provider: str | None,
    model: str | None,
    temperature: float | Callable[[LoadResult], float | None] | None,
    pricing_path: str | Path | None = None,
    skip_api_key_check: bool = False,
) -> CommandPrelude:
    """One preamble for every command that can spend API tokens.

    Composes the standard paid-command sequence: load config + pricing →
    resolve provider/model → gate the API key. Commands only add their
    command-specific parsing after this returns; none of the load/resolve/
    gate logic may be duplicated per command.

    Args:
        config_path: Optional explicit default_config.yml path.
        provider: CLI --provider override (None = config default).
        model: CLI --model override (None = config default).
        temperature: Effective temperature — a plain float (CLI flag), None
            (command has no temperature), or a callable evaluated on the loaded
            config for the command's own section default (e.g.
            ``lambda lr: lr.unified_config.paper.temperature``).
        pricing_path: Optional explicit fact-source providers directory.
        skip_api_key_check: Forwarded to the gate (``--dry-run`` passes True).
    """
    load_result, config_manager, pricing_map, pricing_source = bootstrap_command(
        config_path,
        pricing_path=pricing_path,
    )
    effective_temperature = temperature(load_result) if callable(temperature) else temperature
    final_provider, final_model = resolve_and_prepare(
        config_manager,
        cli_provider=provider,
        cli_model=model,
        temperature=effective_temperature,
    )
    gate_api_key_or_exit(config_manager, final_provider, skip_api_key_check=skip_api_key_check)
    return CommandPrelude(
        load_result=load_result,
        config_manager=config_manager,
        provider=final_provider,
        model=final_model,
        pricing_map=pricing_map,
        pricing_source=pricing_source,
    )
