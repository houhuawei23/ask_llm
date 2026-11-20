# Ask LLM - Agent Guide

> Agent-focused documentation for the Ask LLM project - a modern CLI tool for calling multiple LLM APIs.

## Project Overview

**Ask LLM** is a modern command-line tool for calling multiple LLM APIs (DeepSeek, Qwen, etc.) with an elegant interface. It is built with:

- **Typer** - Modern CLI framework with type hints
- **Pydantic** - Data validation and serialization
- **Rich** - Beautiful console output
- **Loguru** - Powerful logging
- **litellm** - LLM adapter backend (first-party adapter in `core/provider_adapter.py`)

## Project Structure

The package is organized along two axes: **layers** (cli → services → domain
packages → core/utils/config) and **domains** (engine / batch / translation /
mdformat / paper). Import direction is enforced by `tests/test_layering.py`:
domain packages depend on `engine` and the kernel but never on each other,
except two sanctioned edges — `translation → batch` and `paper → batch`
(both run on the batch task machinery).

```
ask_llm/
├── src/ask_llm/              # Main package
│   ├── __init__.py           # Version info
│   ├── __main__.py           # python -m entry point
│   ├── cli/                  # Typer CLI package
│   │   ├── app.py            # Typer app assembly and global callback
│   │   ├── commands/         # Per-command modules (ask, chat, batch, trans, paper, format_cmd, config, diagnose)
│   │   ├── common.py         # Shared CLI helpers
│   │   ├── options.py        # Shared Annotated option aliases (provider/model/retries/report/...)
│   │   ├── session.py        # CLI bootstrap (resolve_and_prepare, gate_api_key_or_exit)
│   │   └── errors.py         # CLI error mapping (cli_errors context manager, raise_unexpected_cli_error)
│   ├── core/                 # Kernel: shared spine, imports no domain package
│   │   ├── models.py                  # Pydantic data models (ChatMessage/ChatHistory, RequestMetadata)
│   │   ├── protocols.py               # LLMProviderProtocol (+ ReasoningChunk, TokenUsage)
│   │   ├── constants.py               # APPROX_TOKEN_SAFETY_FACTOR, TaskKind, MAX_CONCURRENCY, defaults
│   │   ├── checkpoint.py              # Generic atomic checkpoint base (tmp + os.replace)
│   │   ├── text_splitter.py           # TextChunk + detect_file_type + shared position-aware chunk joiner
│   │   ├── markdown_structure.py      # Single-pass parser: fences, frontmatter, heading spans
│   │   └── binary_splitter.py         # BinarySplitter + TokenBudget (safety factor, prompt_overhead, hard split)
│   ├── engine/               # LLM execution engine + execution vocabulary
│   │   ├── task_models.py             # BatchTask/BatchResult/ModelConfig/TaskStatus (shared execution types)
│   │   ├── processor.py               # RequestProcessor (prompt format + LLM call)
│   │   ├── task_executor.py           # Single-config attempt: rate-limit + adapter + stream + metadata
│   │   ├── stream_collector.py        # Streaming + token collection (pure)
│   │   ├── provider_adapter.py        # First-party litellm-backed adapter
│   │   ├── provider_manager.py        # Build provider adapter cache for a batch
│   │   ├── concurrent.py              # BoundedRetryRunner (single-queue scheduler + retry heap + SIGINT)
│   │   ├── progress_presenter.py      # Per-worker Rich progress bars
│   │   ├── error_keywords.py          # Single authority: (keyword -> category, transient) rule table
│   │   ├── telemetry.py               # LogContext, bind_context
│   │   └── chat.py                    # Interactive chat session (from_initial_context bootstrap)
│   ├── batch/                # Batch task-run machinery (shared by translation/paper)
│   │   ├── processor.py               # GlobalBatchProcessor (retry gating + lane pool sizing)
│   │   ├── checkpoint.py              # Concrete checkpoint for batch/translation tasks
│   │   ├── command_runner.py          # run_with_checkpoint (shared checkpoint lifecycle for batch/trans/paper)
│   │   ├── execution_report.py        # Structured execution reports + shared export_execution_report (--report)
│   │   ├── loader.py                  # Batch YAML config loading (strict validation)
│   │   ├── exporter.py                # Batch result export (streaming iterencode)
│   │   └── service.py                 # Batch orchestration (run_batch_from_config + print/export)
│   ├── translation/          # Translation domain
│   │   ├── translator.py              # Translation prompt assembly
│   │   ├── response_parser.py         # unwrap_translation_payload (JSON / LaTeX-escape repair)
│   │   ├── text_file.py               # Per-file text/markdown translation
│   │   ├── notebook_file.py           # Per-notebook translation
│   │   ├── notebook_cells.py          # Jupyter notebook markdown-cell translation
│   │   ├── options.py                 # TranslationOptions / *JobResult / *SessionResult
│   │   ├── chunk_balance.py           # rebalance_translation_chunks (routes through BinarySplitter)
│   │   ├── path_resolver.py           # resolve_trans_input_paths / is_directory_output / resolve_translation_output_path
│   │   ├── exporter.py                # Translation export
│   │   └── service.py                 # Translation aggregator (delegates to text/notebook collaborators)
│   ├── mdformat/             # Markdown formatting domain
│   │   ├── chunked_llm_job.py         # Shared job skeleton + FormatEngine seam (routes through TaskExecutor)
│   │   ├── heading_formatter.py       # Heading format pipeline
│   │   ├── body_formatter.py          # Body format pipeline (frontmatter carve + position-aware reassembly)
│   │   ├── checkpoint.py              # Format checkpoint v2 (original_text + chunk_spans for lossless resume)
│   │   ├── pipeline.py                # Single-file format workflow (title/body dispatch)
│   │   ├── path_discovery.py          # Markdown path discovery
│   │   └── service.py                 # Format orchestration (run_format + resume)
│   ├── paper/                # Paper explanation domain
│   │   ├── pipeline.py                # Paper pipeline domain model + YAML loader
│   │   ├── explain.py                 # Paper explanation pipeline
│   │   └── service.py                 # Paper explain orchestration (returns PaperSessionResult)
│   ├── services/            # Cross-domain glue only
│   │   ├── ask_service.py              # Single-request incl. streaming iter_stream (0 typer, returns dataclass)
│   │   └── dry_run.py                  # Cost/size estimation shared by batch/trans/format dry runs
│   ├── config/              # Configuration management (leaf layer)
│   │   ├── loader.py                   # ConfigLoader (single model_validate pass)
│   │   ├── env.py                      # ${VAR} + ASK_LLM_* overrides
│   │   ├── merge.py                    # _deep_merge + provenance (record_leaves)
│   │   ├── fact_source.py              # API-Providers fact-source catalog reader (direct read)
│   │   ├── user_config.py              # tiny ~/.config/ask_llm/config.yml (default_provider/default_instance)
│   │   ├── unified_config.py           # UnifiedConfig (single source: providers + behavior sections)
│   │   ├── context.py                  # service-locator: get_config_or_none (runtime-leaf, typing-only loader import)
│   │   ├── manager.py                  # ConfigManager (provider/model overrides)
│   │   └── models.py                   # ProviderConfig — keeps config a leaf layer
│   └── utils/               # Infrastructure utilities (no domain imports)
│       ├── engine_facade.py            # facade over the litellm-backed adapter (create_engine_adapter)
│       ├── provider_cache.py           # ProviderAdapterCache (process-wide LRU)
│       ├── model_limits.py             # DeepSeek max_tokens caps + ModelLimits
│       ├── api_key_gate.py             # Pure key checks + UnresolvedAPIKeyError (interactive gate lives in cli.session)
│       ├── rate_limiter.py             # GlobalRateLimiter (per-(provider,model) token bucket)
│       ├── token_counter.py            # TokenCounter (cl100k_base approximation for DeepSeek/Qwen)
│       ├── console.py                  # Rich + loguru console wrapper
│       ├── file_handler.py             # File I/O with on_chunk progress callbacks
│       ├── export_formats.py           # detect_export_format (single extension table)
│       ├── pricing.py                  # Pricing lookup
│       ├── prompt_resolver.py          # Prompt loading (@ prefix) + expand_prompt ({content} replace semantics)
│       ├── preflight.py                # Pre-run API health probes (shared by batch validation + CLI gate)
│       └── interactive_config.py       # Interactive provider/key configuration
├── tests/                  # Tests
│   ├── unit/               # Unit tests
│   ├── integration/        # Integration tests
│   ├── fakes.py            # Provider-level fakes for the engine seam (FormatEngine)
│   └── conftest.py         # Pytest fixtures
├── docs/                   # Documentation
├── prompts/                # Prompt templates (paper/, md-*-format, trans, ...) — symlinked into src/ask_llm/prompts
├── pyproject.toml          # Modern Python project config (deps + dynamic version)
├── config.yml              # → ~/.config/ask_llm/config.yml symlink (gitignored convenience)
└── default_config.yml      # Unified configuration (run `ask-llm config init` to create)
```

## Coding Conventions

### Style Guide

- **Formatter**: Ruff (replaces Black)
- **Line length**: 100 characters
- **Target Python**: 3.10+
- **Quote style**: Double quotes
- **Import style**: Use `isort` compatible imports (handled by Ruff)

### Type Hints

- Use type hints for function signatures
- Use `X | None` for nullable values (Python 3.10+ syntax)
- Use `Annotated[Type, ...]` for Typer CLI arguments
- Pydantic models for data validation

Example:
```python
from typing import Annotated

def process(
    content: str,
    model: str | None = None,
    temperature: Annotated[float, typer.Option()] = 0.7
) -> ProcessingResult:
    ...
```

### Docstrings

Use **Google style** docstrings:

```python
def process_content(content: str, template: str) -> str:
    """Process content with template.

    Args:
        content: Input content to process.
        template: Template string with {content} placeholder.

    Returns:
        Processed content string.

    Raises:
        ValueError: If template is invalid.
    """
```

### Error Handling

- Use specific exceptions (`FileNotFoundError`, `ValueError`, `RuntimeError`)
- Convert exceptions to user-friendly messages via `console.print_error()`
- Exit with appropriate codes using `raise typer.Exit(code)`

### Logging

Use Loguru's `logger`:
```python
from loguru import logger

logger.debug("Debug info")
logger.info("Information")
logger.warning("Warning")
logger.error("Error occurred")
```

## Build & Test Commands

### Installation

```bash
# Development install
pip install -e ".[dev]"

# Or specific extras
pip install -e ".[lint]"
pip install -e ".[security]"
```

### Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/ask_llm --cov-report=html

# Run specific test file
pytest tests/unit/test_models.py -v

# Run integration tests
pytest tests/integration -v
```

### Code Quality

```bash
# Ruff - lint and format
ruff check src/ask_llm/
ruff check --fix src/ask_llm/
ruff format src/ask_llm/

# MyPy - type checking
mypy src/ask_llm --ignore-missing-imports

# Pydocstyle - docstring checking
pydocstyle src/ask_llm/

# Bandit - security scanning
bandit -r src/ask_llm/ -ll

# Safety - dependency vulnerability check
safety check

# Pre-commit hooks
pre-commit run --all-files
```

### One-Click Check Script

```bash
./scripts/check_code_quality.sh
```

## Key Dependencies

| Package | Purpose | Version |
|---------|---------|---------|
| typer | CLI framework | >=0.9.0 |
| rich | Console output | >=13.0.0 |
| pydantic | Data validation | >=2.0.0 |
| loguru | Logging | >=0.7.0 |
| litellm | LLM adapter backend | >=1.63.0,<2.0.0 |
| tiktoken | Token counting | >=0.5.0 |
| tqdm | Progress bars | >=4.65.0 |
| pyyaml | YAML support | >=6.0.0 |
| nbformat | Jupyter notebook support | >=5.0.0 |

## Configuration

### Unified Configuration (default_config.yml)

The tool uses a single `default_config.yml` for all settings. Run `ask-llm config init` to create a template.

Search order: `--config` > `./default_config.yml` > `~/.config/ask_llm/` > `/etc/ask_llm/` > package built-in.

Sections: `general`, `translation`, `batch`, `file`, `format_heading`, `format_body`, `token`, `paper`, `rate_limits`, `project_root_markers`.
Use `${VAR}` in YAML for environment variable substitution.

Provider data (base_url, key references, models/instances, pricing) comes from the
**API-Providers fact source** (`~/workspace/90_System/API-Providers/providers/`), read
directly by `config/fact_source.py` — there is no generated providers.yml anymore.
An ask-llm "model" is a fact-source *instance* (`instances/*.yml` with
`targets ∋ ask-llm`, `api == chat-completions`); credentials resolve via the
instance's `key_env` environment variable.

Selection defaults live in the tiny `~/.config/ask_llm/config.yml`
(`default_provider`, `default_instance`, optional `providers_dir`; see
`docs/config.example.yml`). Resolution chain (no silent fallbacks — every
fallback logs INFO, a missing default is an error listing the options):

    provider:  CLI --provider > ASK_LLM_DEFAULT_PROVIDER > config.yml > error
    model:     CLI --model > ASK_LLM_DEFAULT_MODEL > config.yml default_instance > provider models[0] (INFO)
    providers dir: ASK_LLM_PROVIDERS_DIR > config.yml providers_dir > built-in default

Merge order (lowest → highest): package default_config.yml < fact-source catalog
< user default_config.yml < config.yml < ASK_LLM_* env < CLI.

### CLI Commands

| Command | Description |
|---------|-------------|
| `ask-llm ask [INPUT]` | Process input with LLM |
| `ask-llm chat` | Start interactive chat |
| `ask-llm trans [FILES]` | Translate text/markdown/notebook files |
| `ask-llm batch [CONFIG]` | Batch processing from YAML |
| `ask-llm paper -i FILE` | Explain a paper section-by-section |
| `ask-llm config show` | Display configuration |
| `ask-llm config test` | Test API connections |
| `ask-llm config init` | Generate default_config.yml + config.yml templates |
| `ask-llm config get/set KEY [VALUE]` | Read or write a single config value |
| `ask-llm format [FILES]` | Format Markdown headings or body via LLM |
| `ask-llm diagnose REPORT` | Summarize an execution report from `--report` |

### Example Usage

```bash
# Process a file
ask-llm ask input.txt -o output.txt

# Direct text input
ask-llm ask "Translate to Chinese: Hello world"

# Interactive chat
ask-llm chat -i context.txt -s "You are a helpful assistant"

# Batch processing
ask-llm batch config.yml -o results.json --threads 10

# Format Markdown
ask-llm format doc.md --type title
ask-llm format doc.md --type body
ask-llm format ./notes_dir --max-depth 1
ask-llm format doc.md --type body --resume doc.md.body_checkpoint.json
```

## Architecture Patterns

### Provider Pattern

Provider adapters are built by the facade over the first-party litellm-backed
adapter (`core/provider_adapter.py`):

```python
from ask_llm.utils.engine_facade import create_engine_adapter

provider = create_engine_adapter(provider_config, default_model="gpt-4")
response = provider.call(messages=[...])  # flat str / ReasoningChunk / stream
```

### Config Management

```python
from ask_llm.config.loader import ConfigLoader
from ask_llm.config.context import set_config
from ask_llm.config.manager import ConfigManager

load_result = ConfigLoader.load()  # loads default_config.yml
set_config(load_result)  # required for modules using get_config()
manager = ConfigManager(load_result.unified_config)
manager.set_provider("deepseek")
manager.apply_overrides(model="gpt-4", temperature=0.5)
```

### Service Layer

CLI commands are thin adapters. Heavy workflows (ask, batch, format, translation, paper explain)
are orchestrated by modules under `ask_llm.services.*`, which receive a prepared
`ConfigManager` / `RequestProcessor` and return structured results for the CLI to print/export.

**Convention (v2.26 decision): services MAY print progress and summaries via
`ask_llm.utils.console`** — this is a CLI application, not a library. The hard rules that
remain: services must not import `typer`/`click`, must not call `typer.Exit`, and must
return a structured result the CLI translates into an exit code. Services raise
`ValueError`, `FileNotFoundError`, or `RuntimeError` and let the CLI convert to
user-facing messages and exit codes.

```python
from ask_llm.cli.session import (
    gate_api_key_or_exit,
    load_cli_session,
    resolve_and_prepare,
)
from ask_llm.services.ask_service import AskService

load_result, config_manager = load_cli_session(config_path)
provider, model = resolve_and_prepare(config_manager, cli_provider=provider)
gate_api_key_or_exit(config_manager, provider)
service = AskService(
    config_manager=config_manager,
    unified_config=load_result.unified_config,
    model=model,
)
# After API key checks:
service.set_processor(processor)
result = service.process_to_file(...)
```

### Bounded Concurrency

All I/O-bound batch work (batch, format, translation chunks) should go through the shared
`BoundedRetryRunner` so retries/backoff and in-flight limits live in one place:

```python
from ask_llm.core.concurrent import run_bounded_with_retries

results = run_bounded_with_retries(
    tasks,
    worker,
    max_workers=8,
    max_retries=3,
    retry_delay=1.0,
    retry_delay_max=10.0,
    is_failed=lambda r: r.status == TaskStatus.FAILED,
    error_message=lambda r: r.error or "",
    retry_count_from_result=lambda r: r.retry_count,
    order_key=lambda r: r.task_id,
)
```

### Rate Limiting

`GlobalBatchProcessor` reads `rate_limits` from the active config and caps its thread pool to
the smallest configured `burst_size` among the tasks, preventing workers from blocking on the
rate limiter waiting for tokens.

```python
from ask_llm.utils.rate_limiter import get_global_rate_limiter

limiter = get_global_rate_limiter(config.unified_config.rate_limits)
limiter.acquire("deepseek", "deepseek-chat", timeout=60.0)
```

### Console Output

```python
from ask_llm.utils.console import console

console.print_success("Success message")
console.print_error("Error message")
console.print_info("Info message")
console.print_table(headers=["Name", "Value"], rows=[["k1", "v1"]])
```

## Testing Conventions

### Test Structure

- Unit tests: `tests/unit/`
- Integration tests: `tests/integration/`
- Fixtures in `tests/conftest.py`

### Test Naming

- Test files: `test_*.py` or `*_test.py`
- Test classes: `Test*`
- Test functions: `test_*`

### Pytest Markers

The `unit` / `integration` / `slow` markers are registered in `pyproject.toml`
but optional — existing tests select by directory layout (`tests/unit/`,
`tests/integration/`), so plain test functions are fine. Add a marker only
when you need to filter within a file (`pytest -m slow`).

### Test Isolation

`tests/conftest.py` resets the `config.context` global and the
`GlobalRateLimiter` singleton around every test (autouse). Do not rely on
state set by a previous test; call `set_config(...)` explicitly when needed.
Integration tests that exercise the real execution chain use the fake
in-process adapter pattern from `tests/integration/test_global_runner_e2e.py`
(mock `create_engine_adapter` at `ask_llm.utils.provider_cache`).

## Observability and Performance

### Structured Logging

Use `LogContext` and `bind_context` to inject task/request correlation into Loguru logs:

```python
from ask_llm.core.telemetry import LogContext, bind_context

ctx = LogContext(task_id=task.task_id, provider="deepseek", model="deepseek-chat")
bind_context(ctx).info("Task started")
```

Enable JSON log output with the global `--log-format json` flag.

### Execution Reports

Batch, translation, and paper commands support `--report report.json` to export a
structured report. Inspect reports with:

```bash
ask-llm diagnose report.json
```

### Provider Adapter Cache

`ProviderAdapterCache` keeps HTTP clients warm across runs. Prefer it over creating
adapters directly:

```python
from ask_llm.utils.provider_cache import ProviderAdapterCache

adapter = ProviderAdapterCache.get(provider_config, default_model="gpt-4")
```

## Common Tasks

### Adding a New Command

1. Add command function in `src/ask_llm/cli/commands/` using `@app.command()`
2. Use type hints and `Annotated` for CLI arguments
3. Use `console.print_*` methods for output
4. Add tests in `tests/unit/` or `tests/integration/`

### Adding a New Provider

Requests are routed through litellm model strings (`deepseek/...`, `openai/...`,
`anthropic/...`) by `ask_llm.core.provider_adapter`; add the provider / model
card / ask-llm instance to the API-Providers fact source
(`90_System/API-Providers/providers/<id>/`) — ask-llm picks it up on the next
run (catalog cache is mtime-keyed).

### Adding New Models

1. Add the Pydantic model in its layer (`core/models.py` for domain models, `config/models.py` / `unified_config.py` for configuration)
2. Add tests in `tests/unit/test_models.py`
3. Update documentation

## Important Notes

- **Do not** commit API keys - use environment variables or `.env` files
- **Do not** modify files outside the working directory
- Run pre-commit hooks before committing: `pre-commit run --all-files`
- Enable the repository's tracked git hooks once per clone:
  `git config core.hooksPath .githooks` (secret-scanning pre-commit — gitleaks
  when installed, regex fallback otherwise)
- The project uses modern Python packaging with `pyproject.toml`
- All CLI output should go through `console` utility for consistent formatting

## Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model). \
  2.20.0 review & refactor with assistance from **ZCode** (agent) and **GLM-5.3** (model). \
  2.21.0 bug fixes & consolidation with assistance from **ZCode** (agent) and **GLM-5.3** (model). \
  2.22.0 correctness & dead-code sweep with assistance from **ZCode** (agent) and **GLM-5.3** (model). \
  2.23.0 full-audit repair (3C+10H+~20M), test-chain backfill and repo hygiene with assistance from **Claude Code** (agent). \
  2.24.0 six-phase deep audit (security, paid-work protection, retry/concurrency, parsing/cost/export, dry-run & config & chat enhancements) with assistance from **Claude Code** (agent). \
  2.25.0 API preflight gate + retry visibility (shared utils/preflight.py, interactive continue/exit gate, retry-aware progress labels, resume hints) with assistance from **Claude Code** (agent). \
  2.26.0 architecture-refactor execution (fallback stack deletion, 10 correctness fixes, four-pipeline unification, lossless translation rejoin, dead-code sweep) with assistance from **GLM-5.3-Flash** (agent, OpenCode). \
  2.27.0 litellm migration (llm-api-engine removal, per-call HTTP handler, real token usage) with assistance from **GLM-5.3-Flash** (agent, OpenCode). \
  2.28.0 preflight gate & retry visibility ported onto the refactored pipelines; providers.yml resolved independently of the working directory with assistance from **Claude Code** (agent).
