"""Single-request orchestration service.

Moves the core ``ask`` workflow (load input, prepare prompt, dry-run preview,
non-streaming processing, output path resolution) out of the CLI command so the
command module stays focused on argument parsing, streaming UX, and exit codes.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ask_llm.config.manager import ConfigManager
from ask_llm.config.unified_config import UnifiedConfig
from ask_llm.core.models import ProcessingResult, RequestMetadata
from ask_llm.engine.processor import RequestProcessor
from ask_llm.core.protocols import ReasoningChunk
from ask_llm.utils.file_handler import FileHandler
from ask_llm.utils.prompt_resolver import resolve_prompt_or_template
from ask_llm.utils.token_counter import TokenCounter

# A trailing short alphanumeric extension ("notes.md", "data.v2") marks a
# path-like token; sentences ending in "3.5." or "version 12" do not match.
_PATH_LIKE_SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,8}$")


def _looks_like_path(source: str) -> bool:
    """Heuristic: does this positional input plausibly name a file?"""
    s = source.strip()
    if not s or "\n" in s:
        return False
    if s.startswith("~") or "/" in s or "\\" in s:
        return True
    return bool(_PATH_LIKE_SUFFIX.search(s.split()[-1]))


def validate_input_source(source: str, *, from_input_option: bool) -> None:
    """Fail fast when the input source looks like a path but does not exist.

    ``load_content`` historically treated any non-existent path as literal
    prompt text, so ``ask-llm -i typo.md`` sent (and billed) the string
    "typo.md" as a prompt. Path-looking sources must error instead.

    Args:
        source: The raw input argument.
        from_input_option: True when the source came from ``-i/--input`` —
            that option's contract is a file, so any missing value raises.

    Raises:
        FileNotFoundError: If the source is path-like (or came via
            ``-i/--input``) and does not resolve to an existing file.
    """
    p = Path(source).expanduser()
    if p.is_file():
        return
    if from_input_option or _looks_like_path(source):
        raise FileNotFoundError(
            f"Input file not found: {source}. "
            "If this was meant as literal prompt text, rephrase it so it does "
            "not look like a file path (or pass it via a prompt template)."
        )


@dataclass
class AskResult:
    """Result of a single ``ask`` processing request."""

    content: str
    metadata: RequestMetadata | None = None
    reasoning: str | None = None
    include_metadata: bool = False

    @property
    def output_content(self) -> str:
        """Content formatted for file output (metadata prepended when included).

        E2/2.25: reasoning captured via ``--include-reasoning`` is appended —
        console mode prints it live, but it used to vanish in file mode.
        """
        parts = ""
        if self.metadata and self.include_metadata:
            parts += self.metadata.format()
        parts += self.content
        if self.reasoning:
            parts += "\n\n## Reasoning\n\n" + self.reasoning
        return parts


@dataclass
class AskDryRunInfo:
    """Information produced by ``ask --dry-run``."""

    model: str
    estimated_input_tokens: int
    estimated_words: int
    final_prompt: str
    system_prompt_tokens: int | None = None


class AskService:
    """High-level service for processing a single LLM request."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        unified_config: UnifiedConfig,
        model: str,
        processor: RequestProcessor | None = None,
    ) -> None:
        """Initialize the ask service.

        Args:
            config_manager: Active config manager (provider/model already resolved).
            unified_config: Loaded unified configuration.
            model: Resolved model name.
            processor: Optional processor; must be set before calling process methods
                unless only prepare/dry-run helpers are used.
        """
        self.config_manager = config_manager
        self.unified_config = unified_config
        self.model = model
        self.processor = processor

    def set_processor(self, processor: RequestProcessor) -> None:
        """Set the request processor after API key checks are complete."""
        self.processor = processor

    def _ensure_processor(self) -> RequestProcessor:
        if self.processor is None:
            raise RuntimeError("RequestProcessor is not set on AskService")
        return self.processor

    def load_content(self, source: str, *, show_progress: bool = True) -> tuple[str, bool]:
        """Load input content from a file path or use the string directly.

        ``~`` in the source is expanded, so ``-i '~/notes.md'`` reads the file
        instead of falling through to text mode.

        Args:
            source: File path or direct text input.
            show_progress: Show progress bar when reading a file.

        Returns:
            Tuple of (content, input_is_file).
        """
        input_path = Path(source).expanduser()
        if input_path.exists() and input_path.is_file():
            return FileHandler.read(str(input_path), show_progress=show_progress), True
        return source, False

    def load_prompt_template(self, prompt: str | None) -> str | None:
        """Load prompt template from file or string, ensuring a {content} placeholder.

        Path-like arguments (``@``-prefixed, ``~/...``) are resolved through the
        shared prompt resolver and raise when missing instead of being silently
        treated as literal text (M4).

        Args:
            prompt: Prompt template file path or raw template string.

        Returns:
            Normalized prompt template or None.

        Raises:
            FileNotFoundError: If a path-like prompt does not resolve to a file.
        """
        template = resolve_prompt_or_template(prompt)
        if template is None:
            return None

        if "{content}" not in template:
            template = template + "\n\n{content}"
        return template

    def dry_run(
        self,
        content: str,
        prompt_template: str | None,
        system_prompt: str | None,
    ) -> AskDryRunInfo:
        """Preview prompt and token estimate without making an API call.

        Args:
            content: Input content.
            prompt_template: Prompt template with {content} placeholder.
            system_prompt: Optional system prompt.

        Returns:
            Dry-run information for display.
        """
        template = prompt_template or self.unified_config.general.default_prompt_template
        if "{content}" in template:
            final_prompt = template.replace("{content}", content)
        else:
            final_prompt = f"{template}\n\n{content}"

        stats = TokenCounter.estimate_tokens(final_prompt, self.model)
        system_tokens: int | None = None
        if system_prompt:
            system_tokens = TokenCounter.estimate_tokens(system_prompt, self.model)["token_count"]

        return AskDryRunInfo(
            model=self.model,
            estimated_input_tokens=stats["token_count"],
            estimated_words=stats["word_count"],
            final_prompt=final_prompt,
            system_prompt_tokens=system_tokens,
        )

    def process(
        self,
        content: str,
        *,
        prompt_template: str | None = None,
        system_prompt: str | None = None,
        return_reasoning: bool = False,
        max_tokens: int | None = None,
    ) -> ProcessingResult:
        """Process content non-streamingly and return a result with metadata.

        Args:
            content: Input content.
            prompt_template: Prompt template with {content} placeholder.
            system_prompt: Optional system prompt.
            return_reasoning: Request reasoning content from reasoner models.
            max_tokens: Completion token cap (E1/2.25; omit for provider default).

        Returns:
            Processing result with metadata.
        """
        processor = self._ensure_processor()
        return processor.process_with_metadata(
            content=content,
            prompt_template=prompt_template,
            model=self.model,
            system_prompt=system_prompt,
            return_reasoning=return_reasoning,
            max_tokens=max_tokens,
        )

    def iter_stream(
        self,
        content: str,
        *,
        prompt_template: str | None = None,
        system_prompt: str | None = None,
        include_reasoning: bool = False,
        temperature: float | None = None,
        metadata_out: list[RequestMetadata] | None = None,
    ) -> Iterator[str | ReasoningChunk]:
        """Stream response chunks for the resolved model.

        Owns prompt formatting and model injection so callers only handle
        presentation. With ``include_reasoning`` the stream yields typed
        :class:`ReasoningChunk` pairs (content + reasoning); without it, any
        reasoning chunks are unwrapped to plain content fragments.

        Args:
            content: Input content.
            prompt_template: Prompt template with {content} placeholder.
            system_prompt: Optional system prompt.
            include_reasoning: Request reasoning content from reasoner models.
            temperature: Sampling temperature.
            metadata_out: When given a list, exactly one :class:`RequestMetadata`
                (input/output tokens, latency) is appended after the stream
                completes — so ``--stream --metadata`` reports usage instead of
                silently dropping it.

        Yields:
            Response chunks (content fragments or ReasoningChunk pairs).
        """
        processor = self._ensure_processor()
        start_time = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        if include_reasoning:
            final_prompt = processor.format_prompt(content, prompt_template)
            for chunk in processor.iter_process_raw_stream(
                final_prompt,
                temperature=temperature,
                model=self.model,
                return_reasoning=True,
                system_prompt=system_prompt,
            ):
                if isinstance(chunk, ReasoningChunk):
                    if chunk.content:
                        content_parts.append(chunk.content)
                    if chunk.reasoning:
                        reasoning_parts.append(chunk.reasoning)
                else:
                    content_parts.append(chunk)
                yield chunk
        else:
            for chunk in processor.process(
                content=content,
                prompt_template=prompt_template,
                temperature=temperature,
                model=self.model,
                stream=True,
                system_prompt=system_prompt,
            ):
                text = chunk.content if isinstance(chunk, ReasoningChunk) else chunk
                content_parts.append(text)
                yield text
        if metadata_out is not None:
            output = "".join(content_parts)
            final_prompt = processor.format_prompt(content, prompt_template)
            if system_prompt:
                final_prompt = f"{system_prompt}\n{final_prompt}"
            input_stats = TokenCounter.estimate_tokens(final_prompt, self.model)
            metadata_out.append(
                RequestMetadata.from_execution(
                    provider_name=processor.provider.name,
                    model=self.model,
                    temperature=temperature,
                    default_temperature=processor.provider.config.api_temperature,
                    input_stats=input_stats,
                    output_words=TokenCounter.count_words(output),
                    output_tokens=TokenCounter.count_tokens(output, self.model),
                    latency=time.perf_counter() - start_time,
                )
            )

    def process_to_file(
        self,
        content: str,
        *,
        prompt_template: str | None = None,
        system_prompt: str | None = None,
        include_metadata: bool = False,
        return_reasoning: bool = False,
        max_tokens: int | None = None,
    ) -> AskResult:
        """Process content and prepare file-output result.

        Args:
            content: Input content.
            prompt_template: Prompt template.
            system_prompt: Optional system prompt.
            include_metadata: Prepend metadata to output content.
            return_reasoning: Request reasoning content.

        Returns:
            AskResult ready for writing to disk.
        """
        result = self.process(
            content,
            prompt_template=prompt_template,
            system_prompt=system_prompt,
            return_reasoning=return_reasoning,
            max_tokens=max_tokens,
        )
        return AskResult(
            content=result.content,
            metadata=result.metadata,
            reasoning=result.reasoning,
            include_metadata=include_metadata,
        )

    def determine_output_path(
        self,
        source: str,
        input_is_file: bool,
        output: str | None,
    ) -> str:
        """Determine the final output path for a file-mode request.

        Args:
            source: Original input source.
            input_is_file: Whether the source was a file path.
            output: Explicit -o/--output value, if any.

        Returns:
            Resolved output file path.
        """
        if input_is_file:
            return FileHandler.generate_output_path(source, output)
        return output or self.unified_config.general.default_output_filename

    def write_output(self, output_path: str, content: str, *, force: bool = False) -> None:
        """Write output content to disk.

        Args:
            output_path: Destination file path.
            content: Content to write.
            force: Overwrite existing file.
        """
        FileHandler.write(output_path, content, force=force)
