# AGENTS.md — ask_llm AI 协作入口

> 面向 AI agent（Claude Code 等）的可机械执行子集。规则冲突以 [`CONVENTIONS.md`](CONVENTIONS.md) 为准；
> 分层与设计原因见 [`docs/architecture.md`](docs/architecture.md)。环境：`.venv/`（uv 管理），
> Python ≥ 3.10，包为 editable 安装（改源码无需重装）；**一切命令用 `uv run` 前缀**，
> 环境重建用 `uv sync --extra dev`。

## 目录指针

| 路径 | 作用 |
|---|---|
| `src/ask_llm/cli/app.py` | Typer app 装配、全局 `--version/--debug/--quiet/--log-format` |
| `src/ask_llm/cli/commands/` | 每命令一模块：ask / chat / trans / batch / format_cmd / paper / config / diagnose |
| `src/ask_llm/cli/session.py` | CLI 引导：`load_cli_session` → `resolve_and_prepare` → `gate_api_key_or_exit` |
| `src/ask_llm/engine/task_models.py` | 执行词汇表（BatchTask / BatchResult / TaskStatus） |
| `src/ask_llm/batch/command_runner.py` | `run_with_checkpoint`（batch / trans / paper 共用断点生命周期） |
| `src/ask_llm/utils/engine_facade.py` | ★ 唯一 litellm 接缝（`create_engine_adapter`） |
| `src/ask_llm/config/fact_source.py` | API-Providers 事实源直读（mtime 缓存） |
| `prompts/` | Prompt 模板（`src/ask_llm/prompts` 是 symlink） |
| `tests/test_layering.py` | 分层守卫（import 方向的机器可读定义） |
| `tests/fixtures/providers/` | 测试专用事实源（conftest autouse 指定） |
| `docs/config.example.yml` | `config.yml` 模板；`docs/default_config.example.yml` 为行为覆盖模板 |

完整模块地图与职责表见 [`docs/architecture.md`](docs/architecture.md)；文档入口见 [`docs/README.md`](docs/README.md)。

## 硬性规则

1. **密钥零入库**：任何密钥值 / Authorization 头不得进入代码、文档、提交；开启 `git config core.hooksPath .githooks`（详见 `CONVENTIONS.md` §四）。
2. **不改生成产物与 symlink 内部**：`src/ask_llm/prompts` symlink、egg-info、`uv.lock`（§四）。
3. **不碰测试隔离**：测试不得读真实事实源与真实 `~/.config`；conftest 已隔离，不要"修复"这些 fixture（§四）。
4. **不破坏分层**：import 方向以 `tests/test_layering.py` 为准；新增跨域依赖前先看 `CONVENTIONS.md` §二，特批边只有 `translation→batch`、`paper→batch`。
5. **不引入静默兜底**：配置解析回退必须打 INFO，缺省缺失必须报错（§二、§四）。
6. **不改外部事实源**：`~/workspace/90_System/API-Providers/` 只读（§四）。
7. git 边界：本目录是独立 git 仓库；提交用 conventional commits（§四）。

## 验证命令

```bash
uv run pytest                          # 全量（先跑这个证明没坏）
uv run pytest tests/test_layering.py   # 分层守卫
uv run pytest tests/integration -v
./scripts/check_code_quality.sh        # ruff + mypy + pydocstyle + bandit + pytest 一键门禁
uv run ruff check src/ask_llm && uv run ruff format src/ask_llm
uv run mypy src/ask_llm
uv run ask-llm --version
uv run ask-llm <command> --help        # 参数细节的唯一权威，文档不复述
```

| 改动 | 验证 |
|---|---|
| 任何源码改动 | `uv run pytest`（至少 `tests/test_layering.py` + 相关 unit） |
| 改 import / 移动模块 | 分层守卫必须 PASS；两条特批边仍被使用 |
| 改 CLI 命令 | `uv run ask-llm <command> --help` 正常 + 该命令 unit test |
| 改引擎 / 重试 / 限流 | `tests/integration/test_global_runner_e2e.py` |
| 改配置解析 | `tests/unit/test_fact_source.py` + `test_config*.py`（对照 fixtures/providers 逐字段断言） |
| 改 prompt 模板 | 免重装；跑对应域 dry-run：`uv run ask-llm paper -i X --dry-run` |
