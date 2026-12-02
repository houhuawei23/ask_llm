"""Direct reader for the API-Providers fact source.

Reads ``<providers_dir>/<id>/{provider.yml, models/*.yml, instances/*.yml}``
and produces the same flattened catalog shape the retired ``providers.yml``
render used to carry, so ``ProviderConfig`` / ``UnifiedConfig`` / pricing /
model-limits contracts are unchanged:

    {"providers": {entry_id: {base_url, api_key, default_model, timeout,
                              models: [{name, api_model, request?, ...}]}}}

Selection semantics (mirrors the old ``apictl.py render_ask_llm``):

- provider in: ``type == "llm"`` with a ``protocols.openai`` entry
- model in: instances with ``targets ∋ "ask-llm"`` and no ``api`` field
  (protocol-agnostic profile instances) or ``api == "chat-completions"``;
  the instance ``meta.id`` IS the ask-llm model name
- one catalog entry per provider x credentials group (groups come from
  ``provider.yml credentials``, NOT from instances — instances describe
  model x request profile only; the key is chosen at call time by picking
  the entry); entry id is the provider id for the default group,
  ``"<id>-<cred>"`` otherwise; every entry carries the same model list
- groups without ``key_env`` are skipped with a warning, unless the provider
  is ``no_auth`` (then ``api_key: ""`` and the entry is keyless)

Keys are never read from disk — entries carry ``${KEY_ENV}`` placeholders
that are resolved per :func:`load_catalog` call so in-process env changes are
honored despite the parse cache; resolved ``api_key`` values are ``SecretStr``
(masked in repr/print/logs).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pydantic import SecretStr

from ask_llm.config.env import resolve_env_vars

DEFAULT_PROVIDERS_DIR = Path("/home/hhw/workspace/90_System/API-Providers/providers")
PROVIDERS_DIR_ENV_VAR = "ASK_LLM_PROVIDERS_DIR"

# Runtime-only request keys stripped from instance payloads (placeholders that
# are filled by ask-llm at call time). "model" is already popped when the
# api_model is extracted; `stream` is NOT stripped — the adapter filters it
# per call.
_REQUEST_PLACEHOLDER_KEYS = ("messages", "input", "prompt")


@dataclass(frozen=True)
class Catalog:
    """Flattened fact-source catalog plus keyless bookkeeping."""

    providers: dict[str, dict[str, Any]]
    keyless: frozenset[str] = field(default_factory=frozenset)
    source_dir: Path = DEFAULT_PROVIDERS_DIR


def resolve_providers_dir(user_config: Any = None) -> Path:
    """Fact-source dir: env override > config.yml ``providers_dir`` > default.

    Explicit sources are honored strictly: if ``ASK_LLM_PROVIDERS_DIR`` or
    config.yml ``providers_dir`` is set but missing, that is an error — the
    built-in default is only a fallback when nothing is configured.
    """
    explicit: list[tuple[str, Path]] = []
    env_path = os.getenv(PROVIDERS_DIR_ENV_VAR)
    if env_path:
        explicit.append((f"env {PROVIDERS_DIR_ENV_VAR}", Path(env_path).expanduser()))
    cfg_dir = getattr(user_config, "providers_dir", None)
    if cfg_dir:
        explicit.append(("config.yml providers_dir", Path(cfg_dir).expanduser()))

    for _label, path in explicit:
        if path.is_dir():
            return path
    if explicit:
        tried = "\n".join(f"  {label}: {path}" for label, path in explicit)
        raise FileNotFoundError(
            f"Providers fact source directory not found. Configured:\n{tried}\n"
            f"Fix {PROVIDERS_DIR_ENV_VAR} / config.yml providers_dir, or unset "
            "them to use the built-in default."
        )
    if DEFAULT_PROVIDERS_DIR.is_dir():
        return DEFAULT_PROVIDERS_DIR
    raise FileNotFoundError(
        f"Providers fact source directory not found at {DEFAULT_PROVIDERS_DIR}. "
        f"Set {PROVIDERS_DIR_ENV_VAR} or config.yml providers_dir to the "
        "API-Providers providers/ directory."
    )


def load_catalog(providers_dir: str | Path | None = None, *, use_cache: bool = True) -> Catalog:
    """Load (and resolve ``${VAR}`` placeholders in) the flattened catalog.

    ``providers_dir`` pins the directory explicitly (tests, ``--providers-pricing``,
    ``ConfigLoader.load``); both branches cache the parse per (dir, tree mtime)
    so repeated loads share one build — pass ``use_cache=False`` to force a
    fresh walk. Without ``providers_dir`` the directory resolves via
    :func:`resolve_providers_dir`.
    """
    if providers_dir is not None:
        source = Path(providers_dir).expanduser()
        if not source.is_dir():
            # Graceful like the retired providers.yml readers: pricing/limits
            # callers degrade to "no data found" instead of aborting the
            # command (a typo'd --providers-pricing must not kill a run).
            logger.warning(f"Providers directory not found: {source}; using an empty catalog")
            return Catalog(providers={}, keyless=frozenset(), source_dir=source)
        tree_mtime = _tree_mtime_ns(source)
        if use_cache and tree_mtime != 0:
            catalog, _source = _load_catalog_cached(str(source), tree_mtime)
        else:
            catalog, _source = _build_catalog(source)
        return _resolve_catalog(catalog)

    warn_legacy_env_var()
    source = resolve_providers_dir()
    tree_mtime = _tree_mtime_ns(source)
    if tree_mtime == 0:
        return Catalog(providers={}, keyless=frozenset(), source_dir=source)
    if use_cache:
        catalog, _source = _load_catalog_cached(str(source), tree_mtime)
    else:
        catalog, _source = _build_catalog(source)
    return _resolve_catalog(catalog)


def clear_catalog_cache() -> None:
    """Drop the cached catalog (used by tests and env changes)."""
    _load_catalog_cached.cache_clear()


def keyless_provider_names() -> frozenset[str]:
    """Entry ids that need no API key (``no_auth`` providers)."""
    try:
        return load_catalog().keyless
    except Exception:
        return frozenset()


def warn_legacy_env_var() -> None:
    """One-time warning for the removed ``ASK_LLM_PROVIDERS_YML`` override."""
    global _legacy_env_warned
    if os.getenv("ASK_LLM_PROVIDERS_YML") and not _legacy_env_warned:
        logger.warning(
            "ASK_LLM_PROVIDERS_YML is removed; provider config now comes from "
            f"the fact source dir (use {PROVIDERS_DIR_ENV_VAR} instead)."
        )
        _legacy_env_warned = True


_legacy_env_warned = False


def _resolve_catalog(catalog: Catalog) -> Catalog:
    """Resolve ``${VAR}`` placeholders per call; the cached copy stays raw.

    ``resolve_env_vars`` builds new containers, so the cached catalog is never
    mutated and in-process env changes stay effective. Resolved ``api_key``
    values are wrapped in ``SecretStr`` so any repr/print/log of the catalog
    masks the key instead of leaking it; real values are only unwrapped at
    the provider boundary (``ProviderConfig.api_key`` is itself ``SecretStr``).
    """
    resolved = resolve_env_vars(catalog.providers)
    for entry in resolved.values():
        if isinstance(entry.get("api_key"), str):
            entry["api_key"] = SecretStr(entry["api_key"])
    return Catalog(
        providers=resolved,
        keyless=catalog.keyless,
        source_dir=catalog.source_dir,
    )


@lru_cache(maxsize=4)
def _load_catalog_cached(dir_str: str, tree_mtime_ns: int) -> tuple[Catalog, Path]:
    """Parse the fact source once per (dir, tree mtime)."""
    del tree_mtime_ns  # cache key only
    return _build_catalog(Path(dir_str))


def _tree_mtime_ns(source: Path) -> int:
    """Max mtime over all fact-source YAML files; 0 when none exist."""
    mtimes: list[int] = []
    for p in source.rglob("*.yml"):
        try:
            if p.is_file():
                mtimes.append(p.stat().st_mtime_ns)
        except OSError:
            continue  # vanished mid-walk
    return max(mtimes, default=0)


def _read_yaml(path: Path) -> dict[str, Any] | None:
    """Parse a YAML mapping file; warn-and-skip on any failure."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        logger.warning(f"Skipping unreadable fact-source file {path}: {e}")
        return None
    return data if isinstance(data, dict) else None


def _build_catalog(source: Path) -> tuple[Catalog, Path]:
    """Walk the fact source and build the flattened catalog."""
    providers: dict[str, dict[str, Any]] = {}
    keyless: set[str] = set()

    for prov_dir in sorted(source.iterdir()):
        if not prov_dir.is_dir() or prov_dir.name.startswith("_"):
            continue
        raw = _read_yaml(prov_dir / "provider.yml")
        if raw is None:
            continue
        entries, entry_keyless = _flatten_provider(raw, prov_dir)
        providers.update(entries)
        keyless.update(entry_keyless)

    logger.debug(f"Fact source catalog built from {source}: {len(providers)} provider entries")
    return Catalog(providers=providers, keyless=frozenset(keyless), source_dir=source), source


def _flatten_provider(
    raw: dict[str, Any], prov_dir: Path
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Build catalog entries for one provider (one per credentials group)."""
    if raw.get("type") != "llm":
        return {}, set()
    if (raw.get("render") or {}).get("ask_llm") is False:
        return {}, set()
    protocols = raw.get("protocols") or {}
    openai_cfg = protocols.get("openai") or {}
    base_url = openai_cfg.get("base_url")
    if not base_url:
        return {}, set()

    provider_id = raw.get("id") or prov_dir.name
    instances = _load_ask_llm_instances(prov_dir, raw.get("default_model"))
    if not instances:
        return {}, set()

    credentials = raw.get("credentials") or {}
    timeout = raw.get("timeout", 300.0)
    no_auth = bool(raw.get("no_auth"))

    # Groups come from provider.yml credentials (not from instances): every
    # entry exposes the same model list and differs only in api_key.
    if no_auth or not credentials:
        groups: dict[str, dict[str, Any]] = {"default": {}}
    else:
        groups = dict(credentials)

    entries: dict[str, dict[str, Any]] = {}
    keyless: set[str] = set()
    for cred, cred_cfg in sorted(groups.items()):
        entry_id = provider_id if cred == "default" else f"{provider_id}-{cred}"
        key_env = (cred_cfg or {}).get("key_env")

        if no_auth or not credentials:
            api_key = ""
            keyless.add(entry_id)
        elif not key_env:
            logger.warning(
                f"Skipping provider entry '{entry_id}': credentials group '{cred}' has no key_env"
            )
            continue
        else:
            api_key = f"${{{key_env}}}"

        default_model = next(
            (i["name"] for i in instances if "default" in (i.get("targets") or [])),
            instances[0]["name"],
        )
        entries[entry_id] = {
            "base_url": base_url,
            "api_key": api_key,
            "default_model": default_model,
            "timeout": timeout,
            "models": [i["entry"] for i in instances],
        }
    return entries, keyless


def _load_model_cards(prov_dir: Path) -> dict[str, dict[str, Any]]:
    """Model cards keyed by their official API model id."""
    cards: dict[str, dict[str, Any]] = {}
    for path in sorted((prov_dir / "models").glob("*.yml")):
        card = _read_yaml(path)
        if card and card.get("id"):
            cards[card["id"]] = card
    return cards


def _load_ask_llm_instances(
    prov_dir: Path, provider_default_model: str | None
) -> list[dict[str, Any]]:
    """Instances targeted at ask-llm via chat-completions, sorted by filename.

    Each item: ``{name, targets, entry}`` where ``entry`` is the flattened
    model record (name/api_model/request + card-derived fields).
    """
    inst_dir = prov_dir / "instances"
    if not inst_dir.is_dir():
        return []

    cards = _load_model_cards(prov_dir)
    collected: list[dict[str, Any]] = []
    for path in sorted(inst_dir.glob("*.yml")):
        inst = _read_yaml(path)
        if inst is None:
            continue
        meta = inst.get("meta") or {}
        targets = meta.get("targets") or []
        if "ask-llm" not in targets:
            continue
        inst_api = meta.get("api")
        # 画像实例（无 api 字段）的 canonical 请求就是 chat-completions 形态；
        # 其余 api-bound 契约（messages/responses/fim/…）不进 ask-llm。
        if inst_api is not None and inst_api != "chat-completions":
            continue
        request = dict(inst.get("request") or {})
        api_model = request.pop("model", None) or provider_default_model
        for placeholder in _REQUEST_PLACEHOLDER_KEYS:
            request.pop(placeholder, None)
        if not api_model:
            logger.warning(f"Instance {path} has no request.model; skipping")
            continue
        name = meta.get("id") or path.stem
        collected.append(
            {
                "name": name,
                "targets": targets,
                "entry": _model_entry(name, str(api_model), request, cards),
            }
        )
    return collected


def _model_entry(
    name: str,
    api_model: str,
    request: dict[str, Any],
    cards: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Flatten one instance + its model card into a catalog model record."""
    entry: dict[str, Any] = {"name": name, "api_model": api_model}
    if request:
        entry["request"] = request

    card = cards.get(api_model) or {}
    if card.get("context_window"):
        entry["context_length"] = card["context_window"]
    max_output_tokens = card.get("max_output_tokens")
    if max_output_tokens:
        entry["max_output"] = {
            "default": card.get("max_output_default")
            or (card.get("default_output_tokens") or {}).get("thinking")
            or max_output_tokens,
            "maximum": max_output_tokens,
        }
    capabilities = card.get("capabilities") or {}
    entry["functions"] = {"json_output": bool(capabilities.get("json_output", True))}

    pricing = _flat_pricing(card.get("pricing"))
    if pricing:
        entry["pricing_per_million_tokens"] = pricing
    currency = (card.get("pricing") or {}).get("currency")
    if currency or (card.get("pricing") or {}).get("periods"):
        entry["pricing_currency"] = currency
    return entry


def _flat_pricing(pricing: dict[str, Any] | None) -> dict[str, float] | None:
    """Flatten a card's pricing block (periods → off_peak or first period)."""
    if not isinstance(pricing, dict):
        return None
    periods = pricing.get("periods")
    if isinstance(periods, dict) and periods:
        period = periods.get("off_peak") or next(iter(periods.values()))
    else:
        period = pricing
    if not isinstance(period, dict):
        return None
    flat: dict[str, float] = {}
    # `is not None`, not truthiness: a legitimately free (0.0) price must not
    # fall through to the other field.
    input_price = period.get("input_cache_miss")
    if input_price is None:
        input_price = period.get("input")
    if input_price is not None:
        flat["input"] = input_price
    if period.get("input_cache_hit") is not None:
        flat["input_cache_hit"] = period["input_cache_hit"]
    if period.get("output") is not None:
        flat["output"] = period["output"]
    return flat or None
