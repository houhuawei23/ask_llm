"""Single seam for provider adapter creation (P4.6; litellm backend since 2.27).

Every provider adapter enters ask_llm through this module:

- :func:`create_engine_adapter` — adapter creation (fresh, uncached; for a
  cached adapter use ``ProviderAdapterCache``, which delegates here).

The adapter itself lives in :mod:`ask_llm.engine.provider_adapter`;
``litellm`` is imported lazily and only there.
"""

from __future__ import annotations

from ask_llm.config.models import ProviderConfig
from ask_llm.core.protocols import LLMProviderProtocol
from ask_llm.engine.provider_adapter import LiteLLMProviderAdapter

__all__ = ["create_engine_adapter"]


def create_engine_adapter(
    config: ProviderConfig,
    *,
    default_model: str | None = None,
) -> LLMProviderProtocol:
    """Create a fresh (uncached) litellm-backed provider adapter.

    For connection reuse, prefer ``ProviderAdapterCache.get``, which delegates
    here.
    """
    return LiteLLMProviderAdapter(config, default_model=default_model)
