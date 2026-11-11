"""Shared provider-level fakes for the R1 engine seam.

Format jobs run through ``TaskExecutor`` (single execution engine), so tests
fake the LLM at the provider protocol level (streaming) instead of patching
``RequestProcessor`` methods. ``make_format_engine`` wires a fake provider
into a real ``FormatEngine`` — the same seam the CLI builds.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from typing import Any, ClassVar

from ask_llm.config.models import ProviderConfig
from ask_llm.engine.task_executor import TaskExecutor
from ask_llm.engine.task_models import ModelConfig
from ask_llm.mdformat.chunked_llm_job import FormatEngine

PROVIDER_NAME = "mock"
MODEL_NAME = "mock-model"
MODEL_KEY = f"{PROVIDER_NAME}/{MODEL_NAME}"


def mock_provider_config() -> ProviderConfig:
    """Minimal real ProviderConfig (api_temperature feeds success metadata)."""
    return ProviderConfig(
        api_provider=PROVIDER_NAME,
        api_base="https://mock.local/v1",
        api_temperature=0.7,
    )


class FakeStreamProvider:
    """LLMProviderProtocol fake that streams a canned or computed response.

    Either pass *response* (every call yields it verbatim) or *responder* —
    a callable receiving the raw chunk content, recovered by stripping the
    prompt skeleton of *template* (the ``{content}`` placeholder's prefix and
    suffix) — mirroring the old processor-level echo mocks.
    """

    name = PROVIDER_NAME
    default_model = MODEL_NAME
    available_models: ClassVar[list[str]] = [MODEL_NAME]

    def __init__(
        self,
        *,
        response: str | None = None,
        responder: Callable[[str], str] | None = None,
        template: str | None = None,
    ) -> None:
        self.config = mock_provider_config()
        self._response = response
        self._responder = responder
        self._template = template

    def call(
        self, *, prompt: str | None = None, stream: bool = False, **kwargs: Any
    ) -> Generator[str | None, None, None]:
        if self._responder is not None:
            yield self._responder(self._strip_template(prompt or ""))
        else:
            yield self._response or ""

    def _strip_template(self, prompt: str) -> str:
        if not self._template or "{content}" not in self._template:
            return prompt
        prefix, _, suffix = self._template.partition("{content}")
        body = prompt
        if prefix and body.startswith(prefix):
            body = body[len(prefix) :]
        if suffix and body.endswith(suffix):
            body = body[: -len(suffix)]
        return body

    def test_connection(self) -> tuple[bool, str, float]:
        return True, "ok", 0.0

    def close(self) -> None:
        return None


def make_format_engine(
    *,
    response: str | None = None,
    responder: Callable[[str], str] | None = None,
    template: str | None = None,
) -> FormatEngine:
    """Build a FormatEngine around a fake provider and a real TaskExecutor.

    Rate limiting uses the shared singleton; the "mock" provider has an
    effectively unlimited DEFAULT_LIMITS entry so test calls don't queue.
    """
    provider = FakeStreamProvider(response=response, responder=responder, template=template)
    return FormatEngine(
        executor=TaskExecutor(stream_api=True),
        provider_cache={MODEL_KEY: provider},
        model_config=ModelConfig(provider=PROVIDER_NAME, model=MODEL_NAME),
    )
