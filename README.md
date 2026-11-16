# Ask LLM v2.28.0

A modern command-line tool for calling multiple LLM APIs (DeepSeek, Qwen, etc.) with an elegant interface.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![zread](https://img.shields.io/badge/Ask_Zread-_.svg?style=flat&color=00b0aa&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/houhuawei23/ask_llm)

## Features

- ✨ **Modern CLI** - Built with [Typer](https://typer.tiangolo.com/) and [Rich](https://rich.readthedocs.io/)
- 🔧 **Type Safe** - Full type hints and Pydantic validation
- 📊 **Progress Bars** - Visual feedback for file operations
- 📝 **Rich Logging** - Powered by Loguru, with optional JSON output
- 💬 **Interactive Chat** - Multi-turn conversations with command support
- 🔌 **Multiple Providers** - Support for DeepSeek, Kimi, Ollama (local), and OpenAI-compatible APIs
- 📦 **Batch Processing** - Process multiple tasks concurrently with multi-threading
- 🔄 **Checkpoint / Resume** - Resume interrupted batch, translation, and paper runs
- 🛡️ **Paid-run protection** - dry-run cost estimates, resume checkpoints, and terminal-error aware retries (no burned budget on auth/content errors)
- 📈 **Observability** - Structured execution reports and `ask-llm diagnose` for failure analysis
- ⚡ **Performance Tuning** - Optional non-streaming API calls, tiktoken encoding cache, global per-provider rate limiter, and a shared provider adapter cache

## Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd ask_llm

# Install in development mode (deps come from pyproject.toml)
pip install -e ".[dev]"
```

### Configuration

Provider/model data is read directly from the API-Providers fact source
(`~/workspace/90_System/API-Providers/providers/`) — no generated catalog file.
API keys are environment variables, named in each provider's `provider.yml`
(e.g. `DEEPSEEK_API_KEY`).

```bash
# Set the keys you use (shell profile)
export DEEPSEEK_API_KEY=sk-...

# Defaults: which provider / which instance ("model") to use
ask-llm config init        # writes ~/.config/ask_llm/{config.yml, default_config.yml}
# config.yml: default_provider: deepseek / default_instance: deepseek-flash-no-thinking

# Then verify
ask-llm config show
ask-llm config test
```

Priority: CLI `--provider/--model` > `ASK_LLM_*` env vars > `~/.config/ask_llm/config.yml`
> fact-source defaults. Overrides: `ASK_LLM_PROVIDERS_DIR` (fact-source dir),
`--config` (general settings). See `docs/config.example.yml`.

### Usage

```bash
# Process a file
ask-llm ask input.txt

# Direct text input
ask-llm "Translate to Chinese: Hello world"

# With system prompt for one-shot behavior control
ask-llm ask "What are you?" --system "You are a pirate. Respond in pirate dialect."

# Show reasoning from reasoner models
ask-llm ask "Solve: 12*15" --include-reasoning -m deepseek-reasoner

# Dry-run: preview prompt and token estimate (no API call)
ask-llm ask input.md --dry-run

# Interactive chat mode
ask-llm chat

# With initial context
ask-llm chat -i context.txt -s "You are a helpful assistant"

# Translation (file, directory, or glob)
ask-llm trans document.md
ask-llm trans /path/to/dir/ -o translated/
ask-llm trans *.md --max-parallel-files 5

# Translation with glossary for consistent terminology
ask-llm trans paper.md --glossary glossary.yml

# Faster batch translation: disable streaming API
ask-llm trans /path/to/dir/ -o translated/ --no-stream-api

# Batch processing
ask-llm batch batch-examples/prompt-contents.yml -o results.json

# Paper explanation (Markdown by headings, or arxiv2md-beta directory)
ask-llm paper -i paper.md --run all
ask-llm paper -i path/to/arxiv-paper-dir --run sections

# Paper dry-run: preview sections and token estimates
ask-llm paper -i paper.md --dry-run

# Resume interrupted paper processing
ask-llm paper -i paper.md --resume

# Export an execution report for later diagnosis
ask-llm batch config.yml --report report.json
ask-llm trans document.md --report report.json
ask-llm paper -i paper.md --report report.json

# Diagnose a previously exported report
ask-llm diagnose report.json

# Machine-readable JSON logs
ask-llm batch config.yml --log-format json
```

## Commands

| Command                         | Description                                                               |
| ------------------------------- | ------------------------------------------------------------------------- |
| `ask-llm ask [INPUT]`           | Process input with LLM                                                    |
| `ask-llm ask --system`          | Add system prompt for one-shot behavior control                           |
| `ask-llm ask --include-reasoning` | Show chain-of-thought from reasoner models                              |
| `ask-llm ask --dry-run`         | Preview prompt and token estimate (no API call)                           |
| `ask-llm ask --max-tokens`      | Cap completion tokens (2.25)                                              |
| `ask-llm chat`                  | Start interactive chat                                                    |
| `ask-llm chat /save` + `/resume` | Save a chat session (history + provider/model) and resume it later (2.24) |
| `ask-llm chat /search`          | Search message history                                                    |
| `ask-llm chat /export`          | Export conversation to JSON/Markdown/TXT                                  |
| `ask-llm trans [FILES...]`      | Translate files (supports directory and glob)                             |
| `ask-llm trans --glossary`      | Use terminology glossary for consistent translations                      |
| `ask-llm trans --no-stream-api` | Use non-streaming API calls for higher batch throughput                   |
| `ask-llm trans --dry-run`       | Estimate chunks/tokens/cost, zero network (2.24)                          |
| `ask-llm trans --report`        | Export a structured execution report (2.24)                               |
| `ask-llm format [FILES...]`     | LLM markdown formatting: heading levels (`--type title`) or body (`--type body`); supports `--inplace`, `--resume`, dirs/globs (2.25) |
| `ask-llm format --dry-run`      | Estimate chunks/requests/cost without API calls (2.25)                    |
| `ask-llm paper -i PATH`         | Explain a paper: outputs under `./explain/` next to the file or directory |
| `ask-llm paper --dry-run`       | Preview sections and token estimates                                      |
| `ask-llm paper --resume`        | Skip completed sections when resuming                                     |
| `ask-llm batch [CONFIG]`        | Process batch tasks from YAML config                                      |
| `ask-llm batch --dry-run`       | Estimate requests/tokens/cost without API calls (2.24)                    |
| `ask-llm diagnose REPORT`       | Summarize an execution report produced by `--report` (adds cost estimate in 2.25) |
| `ask-llm config show`           | Display configuration                                                     |
| `ask-llm config test`           | Test API connections                                                      |
| `ask-llm config init`           | Create example config (`--yes` to overwrite without prompting, 2.25)      |
| `ask-llm config get/set KEY`    | Read or write a single config value (2.24)                                |

### Ollama (Local LLM)

Ollama support is built-in. No API key needed — just install and run the Ollama server:

```bash
# Use local model for chat
ask-llm ask "你是谁？" --provider ollama --model qwen3.6

# Translate with local model
ask-llm trans document.md --provider ollama --model qwen3.5:9b

# Format markdown with small local model
ask-llm format file.md --type body \
  -p @prompts/md-body-format.md \
  --provider ollama --model qwen3.5:0.8b \
  --body-concurrency 1
```

Available models: `qwen3.6` (default, 23 GB), `qwen3.5:9b` (6.6 GB), `qwen3.5:0.8b` (1 GB).
For best performance, pre-load the model and reduce concurrency for local inference.
See [docs/ollama.md](docs/ollama.md) for detailed guidance.

### Batch Processing

The `batch` command supports processing multiple tasks concurrently:

```bash
# Basic usage
ask-llm batch batch-examples/prompt-contents.yml

# With options
ask-llm batch config.yml -o results.json -f json --threads 10 --retries 5
```

See [docs/BATCH_USAGE.md](docs/BATCH_USAGE.md) for detailed batch processing documentation.

### Paper explanation (`paper`)

- **Input**: a single `.md` whose **level-2** headings (`## …`) delimit explain sections (subsections `###`+ stay inside the same job), **or** a directory produced by tools like arxiv2md-beta (`paper.yml`, main `*.md`, optional `*-References.md`, `*-Appendix.md`).
- **Runs**: `--run sections` (meta + each recognized section), `--run full` (whole document), `--run all` (both).
- **Output**: `<input_dir>/explain/` (or next to the `.md` file). Files are **numbered in document order**, e.g. `0-meta.explain.md`, `1-abstract.explain.md`, …, `N-full.explain.md`. Recognized **CS/AI-oriented** section titles (among others) map to dedicated prompts: e.g. **Related Work** → `section-related-work.md`, **Model Architecture** → `section-model-architecture.md`. Headings that still do not match any canonical key use `section-generic.md` (`extra:…` keys, filenames like `3-model-architecture.explain.md`). Large **Appendix** sidecars split by `##` use `d-appendices-<slug>.explain.md`.
- **Preamble**: each output file starts with a short **说明** block (source slice + prompt path + one-line summary of the analysis prompt).
- **Length & models**: `paper.max_output_tokens` is the requested completion cap; the CLI sets API `max_tokens` to **min(requested, `max_output.maximum`)** from the fact-source catalog for that model. **DeepSeek** HTTP caps differ by model: **`deepseek-chat`** ≤8192, **`deepseek-reasoner`** ≤65536 (then `min` with YAML). The **full-document** job (`full`) uses `paper.full_model` (default `deepseek-reasoner`). When the API returns reasoning content, it is written under **推理过程（思维链）** before **正文解析**. On API errors, the log includes **`model=`** and **`max_tokens=`** (adapter error fragments).
- **Concurrency**: section jobs use **`GlobalBatchProcessor.process_global_tasks`** (same pipeline as `ask-llm trans`): each job gets its own provider/HTTP client, with Rich per-task progress. Default `paper.concurrency` (`32` in the packaged config; pydantic fallback `5`); override with `ask-llm paper -i ... -j 8`. Use `1` to force sequential calls.
- **Prompts**: canonical tree is `prompts/paper/` at the **repository root** (`ask_llm/prompts/…`). Templates default to **computer science / AI** papers (methodology, experiments, reproducibility, related-work positioning, multiview-style full-paper analysis). Under `src/ask_llm/` the `prompts` entry is a **symlink** to that tree so setuptools package-data stays valid. Override directory via `paper.prompt_dir` in `default_config.yml`.
- **Pipeline mapping**: `paper.pipeline_config` points to `prompts/paper-explain-pipeline.yml` (project overrides). It is **merged** on load with the bundled **`paper-explain-pipeline.defaults.yml`** (same `prompts/` directory): any key omitted in the project file keeps the default. Edit the project file for small deltas; edit or fork `paper-explain-pipeline.defaults.yml` only when changing the canonical registry, heading aliases, or bundled defaults. The package ships `src/ask_llm/prompts` as a symlink to repo `prompts/` so defaults load in dev and in wheels. Override for one run with `ask-llm paper --pipeline /path/to/paper-explain-pipeline.yml`.
- **Multiple full-paper prompts**: `full_prompts` in that YAML lists several templates (e.g. `section-full.md` + `outlines.md`). Each gets a separate API call on the same concatenated body; outputs are `N-full-<stem>.explain.md` (e.g. `N-full-outlines.explain.md`). If only **one** full template is configured, the job key stays `full` and the file remains `N-full.explain.md` (backward compatible).
- **Heading match (configurable)**: `heading_match` is an ordered list of `{ key, aliases }` entries. The splitter uses the same fuzzy rules as before, but you can edit aliases or order in YAML instead of Python.
- **Multiple prompts per section**: `section_prompts` maps a canonical key to several `{ file, label_zh }` entries. Job keys become `abstract:<template-stem>`, …; outputs look like `N-abstract-section-abstract.explain.md`.
- **Merged sections (combos)**: `section_combos` lists `{ id, keys, prompts, output_stem? }`. Bodies of `keys` are concatenated in order; each prompt runs on that merged text. Job keys are `combo:<id>:<template-stem>`. With a single prompt and `output_stem: Abstract-Introduction`, the file is `N-abstract-introduction.explain.md`. Keys that appear only inside combos skip standalone jobs unless you pass that section name explicitly in `--sections` (so you can force a per-section run when experimenting).

## Project Structure

```
ask_llm/
├── prompts/              # Prompt templates (paper/, tech-paper-trans.md, …)
├── src/ask_llm/          # Main package (prompts → symlink to ../prompts)
│   ├── cli/              # Typer CLI (app.py, commands/, common.py, errors.py)
│   ├── core/             # Kernel spine (models, protocols, splitting)
│   ├── engine/           # LLM execution engine + execution vocabulary
│   ├── batch/            # Batch task-run machinery
│   ├── translation/      # Translation domain
│   ├── mdformat/         # Markdown formatting domain
│   ├── paper/            # Paper explanation domain
│   ├── services/         # Cross-domain glue (ask, dry-run)
│   ├── config/           # Configuration
│   └── utils/            # Infrastructure utilities
├── tests/                # Tests
├── docs/                 # Documentation
└── default_config.yml    # Created by `ask-llm config init` in ~/.config/ask_llm/ (not in repo)
```

### Batch, translation, and paper internals

- `ask_llm.cli.session` — shared config load (`ConfigLoader` + `set_config`), `ConfigManager`, CLI overrides, API key gate, pricing hint, and `bootstrap_command()` used by `trans`, `paper`, and `batch`.
- `ask_llm.batch.command_runner` — `run_global_batch_tasks` creates `GlobalBatchProcessor` (in `batch/processor.py`) and runs `process_global_tasks` (optional worker clamp vs. task count for paper).
- `ask_llm.batch.command_runner` — `run_with_checkpoint` shared checkpoint lifecycle (resume filter → run → merge → save → unlink on clean success) for `batch`, `trans`, and `paper`.
- `ask_llm.core.markdown_structure` (kernel) — single-pass Markdown parser (fence ranges, frontmatter, heading spans) consumed by splitting and formatting.
- `ask_llm.core.binary_splitter` — budget-pluggable Markdown splitter (`TokenBudget` with `prompt_overhead`); 
- `ask_llm.mdformat.chunked_llm_job` — shared orchestration base for `HeadingFormatter` / `BodyFormatter` (prompt loading, engine wiring via `FormatEngine`, checkpoint save/resume); format units run through `TaskExecutor` like every other LLM attempt.
- `ask_llm.utils.engine_facade` — facade over the litellm-backed adapter (`ask_llm.engine.provider_adapter`; `create_engine_adapter`). litellm is imported lazily and only there.
- `BatchTask.task_kind` — `"translation"`, `"paper_explain"`, or `"format"` (see `engine/task_models.py`); `paper` builds its tasks in `paper/service.py`, format units are synthetic `BatchTask`s built by `mdformat/chunked_llm_job.py`.
- `ask_llm.translation.service` — aggregator; per-file work lives in `translation/text_file.py` and `translation/notebook_file.py` collaborators.

## Development

### CLI package layout (`ask_llm/cli/`)

The Typer entry point is `ask_llm.cli:run_cli` (see `pyproject.toml` scripts). The former monolithic `cli.py` is split as follows:

| Module          | Role                                                                                                         |
| --------------- | ------------------------------------------------------------------------------------------------------------ |
| `cli/app.py`    | `Typer` app, global `--version` / `--debug` / `--quiet` callback, registers subcommands                      |
| `cli/commands/` | One module per command: `ask`, `chat`, `config`, `batch`, `trans`, `format_cmd` (CLI name `format`), `paper`, `diagnose` |
| `cli/common.py` | Shared helpers (`_config_init`, `_resolve_trans_input_paths`, notebook translation helper)                   |
| `cli/errors.py` | `raise_unexpected_cli_error`, optional `cli_errors` context manager for consistent exit codes and logging    |

Public imports from `ask_llm.cli` remain `app`, `run_cli`, and `_resolve_trans_input_paths` (for tests and tooling).

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=src/ask_llm

# Type checking
mypy src/ask_llm

# Linting
ruff check src/ask_llm
ruff format src/ask_llm
```

## Documentation

See [docs/config.example.yml](docs/config.example.yml) for the user-config reference; [AGENTS.md](AGENTS.md) is the authoritative architecture map.

## Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model). \
  2.20.0 review & refactor with assistance from **ZCode** (agent) and **GLM-5.3** (model). \
  2.21.0 bug fixes & consolidation with assistance from **ZCode** (agent) and **GLM-5.3** (model). \
  2.22.0 correctness & dead-code sweep with assistance from **ZCode** (agent) and **GLM-5.3** (model). \
  2.27.0 litellm migration & 2.28.0 preflight-gate port with assistance from **Claude Code** (agent) and **GLM-5.3** (model).

## License

MIT License
