"""Data models for Ask LLM using Pydantic.

``ProviderConfig`` lives in :mod:`ask_llm.config.models` (2.28.1) so the
config layer does not depend on core.
"""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Message roles in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """A single chat message."""

    role: MessageRole = Field(..., description="Message role")
    content: str = Field(..., description="Message content")
    timestamp: datetime | None = Field(
        default_factory=datetime.now, description="Message timestamp"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "role": "user",
                    "content": "Hello, how are you?",
                    "timestamp": "2024-01-15T10:30:00",
                }
            ]
        }
    }


class ChatHistory(BaseModel):
    """Chat conversation history."""

    messages: list[ChatMessage] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    created_at: datetime = Field(default_factory=datetime.now)

    def add_message(self, role: MessageRole, content: str) -> None:
        """Add a message to the history."""
        self.messages.append(ChatMessage(role=role, content=content))

    def get_messages(self, include_system: bool = True) -> list[dict[str, str]]:
        """Get messages as dictionaries for API calls."""
        msgs = self.messages
        if not include_system:
            msgs = [m for m in msgs if m.role != MessageRole.SYSTEM]
        return [{"role": m.role.value, "content": m.content} for m in msgs]

    def clear(self, keep_system: bool = False) -> None:
        """Clear conversation history."""
        if keep_system:
            self.messages = [m for m in self.messages if m.role == MessageRole.SYSTEM]
        else:
            self.messages.clear()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "provider": self.provider,
            "model": self.model,
            "created_at": self.created_at.isoformat(),
            "messages": [
                {
                    "role": m.role.value,
                    "content": m.content,
                    "timestamp": m.timestamp.isoformat() if m.timestamp else None,
                }
                for m in self.messages
            ],
        }


class RequestMetadata(BaseModel):
    """Metadata for an API request."""

    provider: str = Field(..., description="Provider name")
    model: str = Field(..., description="Model name")
    temperature: float = Field(..., description="Temperature used")
    input_words: int = Field(default=0, description="Input word count")
    input_tokens: int = Field(default=0, description="Input token count")
    output_words: int = Field(default=0, description="Output word count")
    output_tokens: int = Field(default=0, description="Output token count")
    latency: float = Field(..., description="Request latency in seconds")
    timestamp: datetime = Field(default_factory=datetime.now)

    @classmethod
    def from_execution(
        cls,
        *,
        provider_name: str,
        model: str,
        temperature: float | None,
        default_temperature: float,
        input_stats: dict[str, int],
        output_words: int,
        output_tokens: int,
        latency: float,
    ) -> "RequestMetadata":
        """Build metadata for a completed request from its execution stats.

        Centralizes the temperature resolution (per-request override falling
        back to the provider default) that was previously triplicated across
        ``batch_processor`` and ``processor`` — the same code path that caused
        the v2.15.1 adapter dict-vs-object crash (B8 root cause;
        ARCHITECTURE_REVIEW.md §4.1.2 / P1.6).
        """
        return cls(
            provider=provider_name,
            model=model,
            temperature=temperature if temperature is not None else default_temperature,
            input_words=input_stats["word_count"],
            input_tokens=input_stats["token_count"],
            output_words=output_words,
            output_tokens=output_tokens,
            latency=latency,
        )

    def format(self) -> str:
        """Format metadata as a string."""
        lines = [
            "=== API Call Metadata ===",
            f"Provider: {self.provider}",
            f"Model: {self.model}",
            f"Temperature: {self.temperature}",
            f"Input Words: {self.input_words}",
            f"Input Tokens: {self.input_tokens}",
            f"Output Words: {self.output_words}",
            f"Output Tokens: {self.output_tokens}",
            f"Latency: {self.latency:.2f}s",
            f"Timestamp: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            "========================",
            "",
        ]
        return "\n".join(lines)


class ProcessingResult(BaseModel):
    """Result of processing a request."""

    content: str = Field(..., description="Response content")
    metadata: RequestMetadata | None = None
    reasoning: str | None = Field(
        default=None,
        description="Chain-of-thought / reasoning_content when using reasoner models",
    )
