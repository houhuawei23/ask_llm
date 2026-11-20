"""Load per-model pricing from the API-Providers fact source and estimate API cost."""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from ask_llm.config.fact_source import load_catalog

# provider/model -> pricing fields, the shared shape for cost estimation
PricingMap = dict[tuple[str, str], dict[str, float]]


def load_providers_pricing(
    explicit_path: str | Path | None = None,
) -> tuple[dict[tuple[str, str], dict[str, float]], Path | None]:
    """
    Load pricing_per_million_tokens from the fact-source catalog.

    ``explicit_path`` pins a providers directory (tests / ``--providers-pricing``).

    Returns:
        (pricing_map, path_used) where pricing_map maps (provider_id, model_name) to
        {"input", "output", "input_cache_hit"} in CNY per 1M tokens.
    """
    pricing: dict[tuple[str, str], dict[str, float]] = {}
    catalog = load_catalog(explicit_path)
    if not catalog.providers:
        return pricing, None

    for prov_id, prov_cfg in catalog.providers.items():
        # catalog.providers 已注解为 dict[str, dict[str, Any]]，无需 isinstance 防线
        for m in prov_cfg.get("models") or []:
            if not isinstance(m, dict):
                continue
            name = m.get("name")
            if not name:
                continue
            ppm = m.get("pricing_per_million_tokens")
            if not isinstance(ppm, dict):
                continue
            inp = float(ppm.get("input", 0) or 0)
            out = float(ppm.get("output", 0) or 0)
            hit = float(ppm.get("input_cache_hit", 0) or 0)
            pricing[(str(prov_id), str(name))] = {
                "input": inp,
                "output": out,
                "input_cache_hit": hit,
            }
    logger.debug(f"Loaded API pricing from {catalog.source_dir} ({len(pricing)} model entries)")
    return pricing, catalog.source_dir


def estimate_cost_cny(
    pricing_row: dict[str, float],
    input_tokens: int,
    output_tokens: int,
    *,
    input_cache_hit_tokens: int = 0,
) -> float:
    """
    Estimate cost in CNY from per-million token prices.

    input_cache_hit_tokens: portion of input billed at cache-hit rate (rest at input rate).
    """
    inp_rate = pricing_row.get("input", 0.0)
    out_rate = pricing_row.get("output", 0.0)
    hit_rate = pricing_row.get("input_cache_hit", 0.0)

    inp = max(0, int(input_tokens))
    out = max(0, int(output_tokens))
    hit = max(0, min(int(input_cache_hit_tokens), inp))
    miss = inp - hit

    cost = (
        (miss / 1_000_000.0) * inp_rate
        + (hit / 1_000_000.0) * hit_rate
        + (out / 1_000_000.0) * out_rate
    )
    return cost


def lookup_pricing(
    pricing_map: dict[tuple[str, str], dict[str, float]],
    provider: str,
    model: str,
) -> dict[str, float] | None:
    return pricing_map.get((provider, model))


def format_cost_estimate(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_map: dict[tuple[str, str], dict[str, float]],
    *,
    pricing_source: Path | None = None,
    input_cache_hit_tokens: int = 0,
) -> str:
    """Human-readable lines for console (no leading/trailing newlines).

    ``input_cache_hit_tokens`` (audit 4.4): the prompt-cached portion of the
    input is billed at the cache-hit rate — for DeepSeek the hit rate is
    ~1/10th of the miss rate, so pricing cached tokens at the full input rate
    overestimated real cost by a wide margin. Callers pass the hit total when
    their telemetry carries it (0 = unknown, billed at the input rate).
    """
    total = input_tokens + output_tokens
    lines = [
        f"  Tokens: input={input_tokens:,}  output={output_tokens:,}  total={total:,}",
    ]
    row = lookup_pricing(pricing_map, provider, model)
    src = f" ({pricing_source.name})" if pricing_source else ""
    if row is not None:
        cny = estimate_cost_cny(
            row,
            input_tokens,
            output_tokens,
            input_cache_hit_tokens=input_cache_hit_tokens,
        )
        hit_note = (
            f", ¥{row['input_cache_hit']:.2f}/M cached-in" if row.get("input_cache_hit") else ""
        )
        lines.append(
            f"  Estimated cost (CNY){src}: ¥{cny:.4f}  "
            f"(pricing: ¥{row['input']:.2f}/M in{hit_note}, ¥{row['output']:.2f}/M out)"
        )
    else:
        lines.append(
            f"  Estimated cost: unavailable — no pricing_per_million_tokens for "
            f"{provider}/{model} in providers.yml{src or ''}"
        )
    return "\n".join(lines)
