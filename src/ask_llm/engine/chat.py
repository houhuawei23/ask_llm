"""Interactive chat session implementation."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar

from loguru import logger

from ask_llm.core.models import ChatHistory, ChatMessage, MessageRole
from ask_llm.core.protocols import LLMProviderProtocol, ReasoningChunk
from ask_llm.engine.processor import RequestProcessor
from ask_llm.utils.api_key_gate import provider_env_var_name
from ask_llm.utils.console import console
from ask_llm.utils.token_counter import TokenCounter

if TYPE_CHECKING:
    from ask_llm.config.manager import ConfigManager


class ChatSession:
    """Interactive chat session with meta commands."""

    # Meta commands
    META_COMMANDS: ClassVar[dict[str, str]] = {
        "/help": "Show this help message",
        "/info": "Show current session information",
        "/config": "Show current configuration",
        "/providers": "List all available providers",
        "/models": "List available models",
        "/model": "Show or switch model (usage: /model <name>)",
        "/history": "Show conversation history summary",
        "/save": "Save the session (history + provider/model) (usage: /save <file>)",
        "/resume": "Resume a saved session (usage: /resume <file>)",
        "/search": "Search message history (usage: /search <text>)",
        "/export": "Export history (usage: /export <file> [json|md|txt])",
        "/clear": "Clear conversation history",
        "/system": "Show or set system prompt (usage: /system <text>)",
        "/clear-system": "Clear system prompt",
    }

    # Plan 5.4: token budget for the conversation window. Oldest user/assistant
    # rounds are dropped when the history exceeds this; system prompts never
    # count against eviction.
    MAX_HISTORY_TOKENS: ClassVar[int] = 6000

    def __init__(
        self,
        provider: LLMProviderProtocol,
        temperature: float | None = None,
        model: str | None = None,
        history: ChatHistory | None = None,
        config_manager: ConfigManager | None = None,
    ):
        """
        Initialize chat session.

        Args:
            provider: LLM provider instance
            temperature: Sampling temperature
            model: Model name
            history: Existing chat history
            config_manager: Configuration manager for switching providers
        """
        self.provider = provider
        self.temperature = temperature
        self.model = model or provider.default_model
        self.history = history or ChatHistory(provider=provider.name, model=self.model)
        self.config_manager = config_manager

        # Shell command history
        self._last_shell_cmd: str | None = None

    @classmethod
    def from_initial_context(
        cls,
        provider: LLMProviderProtocol,
        *,
        model: str,
        temperature: float | None = None,
        system_prompt: str | None = None,
        initial_context: str | None = None,
        prompt_template: str | None = None,
        config_manager: ConfigManager | None = None,
    ) -> ChatSession:
        """
        Build a session seeded with system prompt and initial context.

        History assembly (correct ``{content}`` replace semantics via
        :meth:`RequestProcessor.create_chat_history`) and the initial assistant
        reply live here so the CLI command only parses arguments. When
        *initial_context* is given, an initial assistant reply is streamed
        before the interactive loop starts.

        Args:
            provider: LLM provider instance.
            model: Resolved model name.
            temperature: Sampling temperature.
            system_prompt: System prompt message.
            initial_context: Initial user context.
            prompt_template: Template for formatting the initial context.
            config_manager: Configuration manager for switching providers.

        Returns:
            Ready-to-start chat session.
        """
        processor = RequestProcessor(provider)
        history = processor.create_chat_history(
            system_prompt=system_prompt,
            initial_context=initial_context,
            prompt_template=prompt_template,
            model=model,
        )
        session = cls(
            provider=provider,
            temperature=temperature,
            model=model,
            history=history,
            config_manager=config_manager,
        )
        if initial_context:
            console.print("[dim]Getting initial response...[/dim]")
            ok = session._stream_assistant_reply()
            if not ok:
                # Plan 5.4: a failed initial reply used to silently drop the
                # seeded context (the generic handler pops the trailing user
                # message). Re-add it so the conversation keeps its context —
                # M14/2.25: the same *templated* content the seed used, not
                # the raw context, so history is identical either way.
                session.history.add_message(
                    MessageRole.USER,
                    processor.format_prompt(initial_context, prompt_template),
                )
                console.print_warning(
                    "Initial reply failed; the seeded context is kept in history."
                )
        return session

    def start(self) -> None:
        """Start interactive chat session."""
        console.print()
        console.print("═" * 50, style="cyan")
        console.print("  Interactive Chat Mode", style="bold cyan")
        console.print("═" * 50, style="cyan")
        console.print()
        console.print("Commands:", style="dim")
        console.print("  Type [bold]/help[/bold] for available commands")
        console.print("  Type [bold]!command[/bold] to execute shell commands")
        console.print("  Type [bold]exit[/bold] or [bold]quit[/bold] to exit")
        console.print()

        logger.info(f"Started chat session with {self.provider.name}")

        try:
            self._chat_loop()
        except KeyboardInterrupt:
            console.print("\n\nGoodbye!", style="green")

    def _chat_loop(self) -> None:
        """Main chat loop."""
        while True:
            try:
                user_input = console.input("[bold green]You:[/bold green] ").strip()

                if not user_input:
                    continue

                # Handle exit
                if user_input.lower() in ("exit", "quit", "q"):
                    console.print("Goodbye!", style="green")
                    break

                # Handle shell commands
                if user_input.startswith("!") and self._handle_shell_command(user_input[1:]):
                    continue

                # Handle meta commands
                if user_input.startswith("/") and self._handle_meta_command(user_input):
                    continue

                # Regular chat message
                self._send_message(user_input)

            except KeyboardInterrupt:
                console.print("\nUse 'exit' or Ctrl+D to quit", style="dim")
            except EOFError:
                console.print("\nGoodbye!", style="green")
                break
            except Exception as e:
                logger.error(f"Error in chat: {e}")
                console.print_error(f"Error: {e}")

    def _send_message(self, content: str) -> None:
        """
        Send message to LLM and display response.

        Args:
            content: User message content
        """
        self.history.add_message(MessageRole.USER, content)
        self._stream_assistant_reply()
        self._trim_history_to_budget()

    def _trim_history_to_budget(self) -> None:
        """Drop the oldest user/assistant rounds over the token budget (5.4).

        System prompts are never evicted. A single oversized round is kept as
        the only round rather than split (the next turn still evicts it).
        """

        def _tokens(content: str) -> int:
            return TokenCounter.count_tokens(content, self.model)

        total = sum(_tokens(m.content) for m in self.history.messages)
        if total <= self.MAX_HISTORY_TOKENS:
            return

        msgs = self.history.messages
        first_turn = next(
            (i for i, m in enumerate(msgs) if m.role != MessageRole.SYSTEM), len(msgs)
        )
        # Keep at least one complete (user+assistant) round: a lone oversized
        # round cannot be satisfied anyway and an empty history breaks context.
        while total > self.MAX_HISTORY_TOKENS and len(msgs) - first_turn > 2:
            evict = msgs[first_turn : first_turn + 2]  # a user+assistant pair
            total -= sum(_tokens(m.content) for m in evict)
            del msgs[first_turn : first_turn + 2]
            logger.debug(
                f"History over token budget ({self.MAX_HISTORY_TOKENS}); dropped the oldest round"
            )

    def _stream_assistant_reply(self) -> bool:
        """Stream an assistant reply for the current history and record it.

        Returns True on success; False after a failure (the caller decides
        whether the trailing user message should be kept).
        """
        # Get messages for API
        messages = self.history.get_messages()

        console.print("[bold blue]Assistant:[/bold blue] ", end="")

        try:
            start_time = time.time()

            # Stream response
            response_parts: list[str] = []
            raw_stream = self.provider.call(
                messages=messages, temperature=self.temperature, model=self.model, stream=True
            )
            # M15/2.25: protocols allow a plain str return; iterating it
            # directly yields characters (pathologically slow rich printing).
            stream: Any = (
                iter([raw_stream]) if isinstance(raw_stream, (str, ReasoningChunk)) else raw_stream
            )

            for chunk in stream:
                if isinstance(chunk, ReasoningChunk):
                    response_parts.append(chunk.content)
                    console.print_stream(chunk.content, end="")
                else:
                    response_parts.append(chunk)
                    console.print_stream(chunk, end="")

            response = "".join(response_parts)
            latency = time.time() - start_time

            console.print()  # Newline after response
            console.print(f"  (Latency: {latency:.2f}s)", style="dim")
            console.print()

            # Add to history
            self.history.add_message(MessageRole.ASSISTANT, response)

            logger.debug(f"Response received: {len(response)} chars in {latency:.2f}s")
            return True

        except Exception as e:
            console.print()
            console.print_error(f"Failed to get response: {e}")
            # Remove user message from history if it was just added
            if self.history.messages and self.history.messages[-1].role == MessageRole.USER:
                self.history.messages.pop()
            return False

    def _handle_meta_command(self, command: str) -> bool:
        """
        Handle meta command.

        Args:
            command: Command string including /

        Returns:
            True if command was handled
        """
        parts = command[1:].split(" ", 1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        handler = getattr(self, f"_cmd_{cmd.replace('-', '_')}", None)
        if handler:
            handler(args)
            return True

        console.print_warning(f"Unknown command: {command}")
        return True

    def _cmd_help(self, args: str) -> None:
        """Show help message."""
        console.print()
        console.print("[bold]Available Commands:[/bold]")

        table_data = []
        for cmd, desc in self.META_COMMANDS.items():
            table_data.append((f"[cyan]{cmd}[/cyan]", desc))

        for cmd, desc in table_data:
            console.print(f"  {cmd:<20} {desc}")

        console.print()
        console.print("[bold]Shell Commands:[/bold]")
        console.print("  [cyan]!command[/cyan]           Execute shell command")
        console.print("  [cyan]!![/cyan]                 Repeat last command")
        console.print()

    def _cmd_info(self, args: str) -> None:
        """Show session info."""
        user_msgs = sum(1 for m in self.history.messages if m.role == MessageRole.USER)
        assistant_msgs = sum(1 for m in self.history.messages if m.role == MessageRole.ASSISTANT)

        # Estimate tokens
        total_tokens = sum(
            TokenCounter.count_tokens(m.content, self.model) for m in self.history.messages
        )

        console.print()
        console.print("[bold]Session Information:[/bold]")
        console.print(f"  Provider: {self.provider.name}")
        console.print(f"  Model: {self.model}")
        temp_display = self.temperature if self.temperature is not None else "default"
        console.print(f"  Temperature: {temp_display}")
        console.print(f"  Messages: {user_msgs} user, {assistant_msgs} assistant")
        console.print(f"  Estimated Tokens: {total_tokens}")
        console.print()

    def _cmd_config(self, args: str) -> None:
        """Show configuration."""
        config = self.provider.config

        console.print()
        console.print("[bold]Current Configuration:[/bold]")
        console.print(f"  Provider: {self.provider.name}")
        console.print(f"  Model: {self.model}")
        console.print(f"  Temperature: {self.temperature}")
        console.print(f"  API Base: {config.api_base}")
        console.print(f"  API Key: {'✓ Configured' if config.api_key else '✗ Not configured'}")
        console.print()

    def _cmd_providers(self, args: str) -> None:
        """List available providers."""
        if not self.config_manager:
            console.print_warning("Provider switching not available")
            return

        providers = self.config_manager.get_available_providers()
        current = self.provider.name

        console.print()
        console.print("[bold]Available Providers:[/bold]")
        for name in providers:
            marker = " [green]✓[/green]" if name == current else ""
            console.print(f"  {name}{marker}")
        console.print()

    def _cmd_models(self, args: str) -> None:
        """List available models."""
        models = self.provider.available_models
        current = self.model

        console.print()
        console.print(f"[bold]Available Models for {self.provider.name}:[/bold]")
        for model_name in models:
            marker = " [green]✓[/green]" if model_name == current else ""
            console.print(f"  {model_name}{marker}")
        console.print()

    def _cmd_model(self, args: str) -> None:
        """Show or switch model."""
        if not args:
            console.print(f"\nCurrent model: [bold]{self.model}[/bold]\n")
            return

        new_model = args.strip()
        available = self.provider.available_models

        if available and new_model not in available:
            console.print_warning(f"Model '{new_model}' not in available list")

        self.model = new_model
        self.history.model = new_model
        console.print_success(f"Switched to model: {new_model}")

    def _cmd_history(self, args: str) -> None:
        """Show conversation history."""
        if not self.history.messages:
            console.print("\nNo messages yet.\n")
            return

        console.print()
        console.print("[bold]Conversation History:[/bold]")

        for i, msg in enumerate(self.history.messages[-10:], 1):
            role_color = {
                MessageRole.SYSTEM: "yellow",
                MessageRole.USER: "green",
                MessageRole.ASSISTANT: "blue",
            }.get(msg.role, "white")

            preview = msg.content[:60].replace("\n", " ")
            if len(msg.content) > 60:
                preview += "..."

            console.print(f"  {i}. [{role_color}]{msg.role.value.upper()}[/{role_color}] {preview}")

        console.print()

    def _cmd_save(self, args: str) -> None:
        """Save the full session (history + provider/model + temperature)."""
        if not args:
            console.print_warning("Usage: /save <filename>")
            return

        filename = args.strip()
        try:
            data = self.history.to_dict()
            data["provider"] = self.provider.name
            data["model"] = self.model
            data["temperature"] = self.temperature
            data["saved_at"] = datetime.now().isoformat()

            with open(filename, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            console.print_success(f"Session saved to: {filename}")
        except Exception as e:
            console.print_error(f"Failed to save: {e}")

    def _cmd_resume(self, args: str) -> None:
        """Resume a session saved via /save (plan 5.4)."""
        if not args:
            console.print_warning("Usage: /resume <filename>")
            return

        filename = args.strip()
        try:
            with open(filename, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            console.print_error(f"Failed to load {filename}: {e}")
            return

        messages = data.get("messages")
        if not isinstance(messages, list):
            console.print_error(f"{filename} is not a saved chat session")
            return

        history = ChatHistory(
            provider=data.get("provider") or self.provider.name,
            model=data.get("model") or self.model,
        )
        for msg in messages:
            try:
                role = MessageRole(str(msg.get("role")))
            except ValueError:
                continue
            content = msg.get("content")
            if content:
                history.add_message(role, content)

        saved_model = data.get("model")
        if saved_model and saved_model != self.model:
            console.print_info(f"Resumed session model: {saved_model}")
        self.model = saved_model or self.model
        self.history = history
        self._trim_history_to_budget()

        user = sum(1 for m in history.messages if m.role == MessageRole.USER)
        assistant = sum(1 for m in history.messages if m.role == MessageRole.ASSISTANT)
        console.print_success(
            f"Session resumed from {filename} ({user} user / {assistant} assistant messages)"
        )

    def _cmd_clear(self, args: str) -> None:
        """Clear conversation history."""
        self.history.clear(keep_system=True)
        console.print_success("Conversation history cleared")

    def _cmd_system(self, args: str) -> None:
        """Show or set system prompt."""
        if not args:
            # Show current system prompt
            system_msgs = [m for m in self.history.messages if m.role == MessageRole.SYSTEM]
            if system_msgs:
                console.print(f"\n[bold]System Prompt:[/bold]\n{system_msgs[-1].content}\n")
            else:
                console.print("\nNo system prompt set.\n")
            return

        # Set system prompt
        # Remove existing system messages
        self.history.messages = [m for m in self.history.messages if m.role != MessageRole.SYSTEM]
        # Add new system prompt
        self.history.messages.insert(0, ChatMessage(role=MessageRole.SYSTEM, content=args))
        console.print_success("System prompt set")

    def _cmd_clear_system(self, args: str) -> None:
        """Clear system prompt."""
        self.history.messages = [m for m in self.history.messages if m.role != MessageRole.SYSTEM]
        console.print_success("System prompt cleared")

    def _cmd_search(self, args: str) -> None:
        """Search message history (literal text; plan 5.4).

        The user input is ``re.escape``d — a pattern like ``"(as of"`` used to
        raise a raw ``re.error`` that fell through to the generic handler.
        """
        import re

        pattern = args.strip()
        if not pattern:
            console.print_warning("Usage: /search <text>")
            return

        escaped = re.escape(pattern)
        matches = [
            (i, m)
            for i, m in enumerate(self.history.messages)
            if re.search(escaped, m.content, re.IGNORECASE)
        ]

        if not matches:
            console.print_info(f"No messages matching: {pattern!r}")
            return

        console.print(f"\n[bold]{len(matches)} match(es) for {pattern!r}:[/bold]")
        for i, msg in matches:
            preview = msg.content[:120].replace("\n", " ")
            if len(msg.content) > 120:
                preview += "..."
            console.print(f"  [{i}] [cyan]{msg.role.value}[/cyan]: {preview}")
        console.print()

    def _cmd_export(self, args: str) -> None:
        """Export history to file."""
        if not args:
            console.print_warning("Usage: /export <file> [json|md|txt]")
            return

        parts = args.strip().split(maxsplit=1)
        filename = parts[0]
        fmt = parts[1].lower() if len(parts) > 1 else None

        # Detect format from extension if not specified
        if not fmt:
            if filename.endswith(".md"):
                fmt = "md"
            elif filename.endswith(".txt"):
                fmt = "txt"
            else:
                fmt = "json"

        try:
            if fmt == "json":
                # Same as /save
                data = self.history.to_dict()
                data["saved_at"] = datetime.now().isoformat()
                with open(filename, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            elif fmt in ("md", "markdown"):
                # Markdown format with alternating sections
                lines = []
                for msg in self.history.messages:
                    if msg.role == MessageRole.SYSTEM:
                        lines.append(f"## System\n\n{msg.content}\n")
                    elif msg.role == MessageRole.USER:
                        lines.append(f"## User\n\n{msg.content}\n")
                    elif msg.role == MessageRole.ASSISTANT:
                        lines.append(f"## Assistant\n\n{msg.content}\n")
                with open(filename, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
            elif fmt in ("txt", "text"):
                # Plain text format
                lines = []
                for msg in self.history.messages:
                    lines.append(f"--- {msg.role.value.upper()} ---")
                    lines.append(msg.content)
                    lines.append("")
                with open(filename, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
            else:
                console.print_warning(f"Unknown format: {fmt}. Use json, md, or txt.")
                return

            console.print_success(f"History exported to: {filename}")
        except Exception as e:
            console.print_error(f"Failed to export: {e}")

    def _scrubbed_shell_env(self) -> dict[str, str]:
        """Child-process env with this session's provider API key removed.

        Keys injected via :func:`apply_interactive_key` land in ``os.environ``
        (llm-engine's ``${VAR}`` resolution needs that); the ``!shell`` escape
        must not leak them into every command the user runs (audit 1.3).
        """
        env = dict(os.environ)
        env.pop(provider_env_var_name(self.provider.name), None)
        return env

    _SHELL_METACHARS = "|;&<>()$`"

    @classmethod
    def _find_unquoted_metachar(cls, cmd: str) -> str | None:
        """Return the first shell metachar outside quotes in *cmd*, else None.

        Quoted metacharacters (``!grep "a|b" file``) are legitimate literal
        arguments; unquoted ones only make sense under a real shell, which the
        ``!`` escape deliberately does not provide (audit 4.6).
        """
        quote: str | None = None
        for ch in cmd:
            if quote:
                if ch == quote:
                    quote = None
            elif ch in ("'", '"'):
                quote = ch
            elif ch in cls._SHELL_METACHARS:
                return ch
        return None

    def _handle_shell_command(self, cmd: str) -> bool:
        """
        Execute shell command.

        Args:
            cmd: Command string (without !)

        Returns:
            True if command was handled
        """
        cmd = cmd.strip()

        if not cmd:
            return False

        # Handle !! (repeat last command)
        if cmd == "!":
            if self._last_shell_cmd:
                cmd = self._last_shell_cmd
            else:
                console.print_warning("No previous command")
                return True

        console.print(f"[dim]$ {cmd}[/dim]")

        try:
            # Audit 4.6: !commands run through execv-style argv (no shell).
            # The old shlex-then-shell=True fallback meant a command like
            # "echo hi | grep hi" was silently executed as argv literals
            # ("|" handed to echo as an argument), while anything that broke
            # shlex escalated to a full shell. Metacharacters are now an
            # explicit rejection — use quotes for literal arguments.
            metachar = self._find_unquoted_metachar(cmd)
            if metachar:
                console.print_error(
                    f"Shell metacharacter {metachar!r} is not supported in !commands "
                    "(no shell interpolation). Quote the argument, or run the "
                    "pipeline in a real shell."
                )
                return True

            try:
                cmd_parts = shlex.split(cmd)
            except ValueError as e:
                console.print_error(f"Cannot parse command ({e}); balance your quotes and retry.")
                return True

            # M16/2.25: record only after validation passes — `!!` must not
            # repeat a command that was just rejected.
            self._last_shell_cmd = cmd

            result = subprocess.run(
                cmd_parts,
                capture_output=True,
                text=True,
                timeout=30,
                env=self._scrubbed_shell_env(),
            )

            if result.stdout:
                console.print(result.stdout.rstrip())
            if result.stderr:
                console.print(result.stderr.rstrip(), style="red")

            if result.returncode != 0:
                console.print(f"[red]Exit code: {result.returncode}[/red]")

        except subprocess.TimeoutExpired:
            console.print_error("Command timed out after 30 seconds")
        except Exception as e:
            console.print_error(f"Command failed: {e}")

        console.print()
        return True
