"""Provider configuration model (moved from ``core.models`` in 2.28.1).

``ProviderConfig`` is a pure config object: it is produced by the config
loader/manager and consumed by the engine seam. Living in ``core`` forced the
whole ``config`` layer to import ``core`` backwards; hosting it here makes
``config`` a true leaf layer again.
"""

from __future__ import annotations

from loguru import logger
from pydantic import BaseModel, Field, SecretStr, ValidationInfo, field_validator


class ProviderConfig(BaseModel):
    """Configuration for an LLM provider."""

    api_provider: str = Field(..., description="Provider identifier")
    api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for authentication (SecretStr: masked in repr/dumps)",
    )
    api_base: str = Field(..., description="API base URL")
    models: list[str] = Field(default_factory=list, description="Available models")
    model_options: dict[str, dict] = Field(
        default_factory=dict,
        description=(
            "Per-model runtime options keyed by display/instance name. "
            "Each entry may carry api_model (sent to the API) and request "
            "(API-native body params merged into the call)."
        ),
    )
    api_temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    api_top_p: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Nucleus sampling parameter"
    )
    max_tokens: int | None = Field(default=None, gt=0, description="Maximum tokens to generate")
    timeout: float = Field(default=60.0, gt=0, description="API timeout in seconds")

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v: SecretStr, info: ValidationInfo) -> SecretStr:
        """Validate API key: warn loudly if empty or carries an unresolved placeholder.

        ``resolve_env_vars`` leaves a literal ``${VAR}`` in place when the referenced
        environment variable is unset (it only logs at DEBUG). Such a placeholder
        must never ship as a real key. We cannot hard-reject at load time because
        config tooling (``config show``/``config test``) and tests legitimately load
        config with env vars unset; instead we warn loudly here so the problem is
        never silent, and the run-boundary gate (``ask_llm.utils.api_key_gate``)
        hard-blocks before any network call. Keyless (no_auth) providers get a
        DEBUG line for the empty-key case instead of a warning.
        """
        provider_name = info.data.get("api_provider", "unknown")
        key = v.get_secret_value()
        # Conventional env var (must match api_key_gate.provider_env_var_name):
        # deepseek -> DEEPSEEK_API_KEY. Inlined to keep this module free of a
        # utils import.
        env_var = f"{provider_name.upper().replace('-', '_')}_API_KEY"
        if "${" in key and "}" in key:
            logger.warning(
                f"Provider '{provider_name}' API key has unresolved ${{...}} "
                f"placeholder. Set {env_var} "
                f"(or the referenced variable) before running; the API-key gate "
                f"will block calls until it resolves."
            )
        elif not key.strip():
            from ask_llm.config.fact_source import keyless_provider_names

            if provider_name in keyless_provider_names():
                logger.debug(f"Provider '{provider_name}' is keyless (no_auth); no API key needed")
            else:
                logger.warning(
                    f"Provider '{provider_name}' has empty API key. "
                    f"Set {env_var} environment variable "
                    f"or configure in default_config.yml"
                )
        return v

    def get_api_key(self) -> str:
        """Return the plain-text API key for provider client construction.

        Prefer attribute access (``SecretStr``) everywhere else so keys stay
        masked in logs, reprs, and ``model_dump(mode='json')`` output.
        """
        return self.api_key.get_secret_value()

    @field_validator("api_base")
    @classmethod
    def validate_api_base(cls, v: str) -> str:
        """Validate API base URL."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("API base URL must start with http:// or https://")
        return v.rstrip("/")


__all__ = ["ProviderConfig"]
