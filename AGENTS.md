# AGENTS.md —— AI 协作约定

> **受众**：AI agent（Claude Code 等）。
> **回答**：操作本项目的边界、入口与验证方式。
> 规则冲突时以 [CONVENTIONS.md](CONVENTIONS.md) 为准；分层与设计原因见
> [docs/architecture.md](docs/architecture.md)。环境：`.venv/`（uv 管理），
> Python ≥3.10，包为 editable 安装（改源码无需重装）；**一切命令用 `uv run` 前缀**，
> 环境重建用 `uv sync --extra dev`。

## 结构速览（关键路径）

| 路径 | 作用 |
|---|---|
| `src/ask_llm/cli/app.py` | Typer app 装配、全局 `--version/--debug/--quiet/--log-format` |
| `src/ask_llm/cli/commands/` | 每命令一模块：ask / chat / trans / batch / format_cmd / paper / config / diagnose |
| `src/ask_llm/cli/session.py` | CLI 引导：`load_cli_session` → `resolve_and_prepare` → `gate_api_key_or_exit` |
| `src/ask_llm/engine/task_models.py` | 执行词汇表（BatchTask/BatchResult/TaskStatus） |
| `src/ask_llm/batch/command_runner.py` | `run_with_checkpoint`（batch/trans/paper 共用断点生命周期） |
| `src/ask_llm/utils/engine_facade.py` | ★ 唯一 litellm 接缝（`create_engine_adapter`） |
| `src/ask_llm/config/fact_source.py` | API-Providers 事实源直读（mtime 缓存） |
| `prompts/` | Prompt 模板（`src/ask_llm/prompts` 是 symlink） |
| `tests/test_layering.py` | 分层守卫（import 方向的机器可读定义） |
| `tests/fixtures/providers/` | 测试专用事实源（conftest autouse 指定） |
| `docs/config.example.yml` | `config.yml` 模板；`docs/default_config.example.yml` 为行为覆盖模板 |

完整模块地图与职责表：[docs/architecture.md](docs/architecture.md)。

## 硬性禁区

1. **密钥零入库**：任何密钥值、Authorization 头不得进入代码/文档/提交；
   开启 `git config core.hooksPath .githooks`（gitleaks pre-commit）。
2. **不改生成产物与 symlink 内部**：`src/ask_llm/prompts` symlink、egg-info、`uv.lock`。
3. **不碰测试隔离**：测试不得读真实事实源与真实 `~/.config`；conftest 已隔离，
   不要"修复"这些 fixture。
4. **不破坏分层**：import 方向以 `tests/test_layering.py` 为准；新增跨域依赖前先看
   [CONVENTIONS.md](CONVENTIONS.md) §三，特批边只有 `translation→batch`、`paper→batch`。
5. **不引入静默兜底**：配置解析回退必须打 INFO，缺省缺失必须报错。
6. **不改外部事实源**：`~/workspace/90_System/API-Providers/` 只读（那是它自己的仓库）。
7. **git 边界**：本目录是独立 git 仓库（`60_Scripts/projects/ask_llm`）；提交信息用
   conventional commits。

## 常用命令

```bash
# 测试（先跑这个证明没坏）
uv run pytest                          # 全量
uv run pytest tests/test_layering.py   # 分层守卫
uv run pytest tests/integration -v

# 质量门禁（ruff + mypy + pydocstyle + bandit + pytest 一键）
./scripts/check_code_quality.sh

# 单项
uv run ruff check src/ask_llm && uv run ruff format src/ask_llm
uv run mypy src/ask_llm

# CLI 实测（项目内 uv run；全局装了 uv tool install . 后可直接 ask-llm）
uv run ask-llm --version
uv run ask-llm <command> --help    # 参数细节的唯一权威，文档不复述
```

## 验证入口（改完代码跑什么）

| 改动 | 验证 |
|---|---|
| 任何源码改动 | `uv run pytest`（至少跑 `tests/test_layering.py` + 相关 unit） |
| 改 import / 移动模块 | 分层守卫必须 PASS；两条特批边使用中（守卫第二用例） |
| 改 CLI 命令 | `uv run ask-llm <command> --help` 输出正常 + 该命令 unit test |
| 改引擎/重试/限流 | `tests/integration/test_global_runner_e2e.py` |
| 改配置解析 | `tests/unit/test_fact_source.py` + `test_config*.py`（对照 fixtures/providers 逐字段断言） |
| 改 prompt 模板 | 不需重装（运行时读取）；跑对应域的 dry-run 实测：`uv run ask-llm paper -i X --dry-run` |

## 常见任务

- **加命令**：`cli/commands/` 新模块 + `app.py` 注册；服务逻辑放 `services/`（不 import typer，
  返回结构化结果）；测试进 `tests/unit/`。
- **加 provider/模型**：只改外部事实源（API-Providers 仓库），ask-llm 下次运行自动拾取；
  本仓库零改动。
- **加 paper 解读模板**：模板放 `prompts/paper/`；注册进 `prompts/paper-explain-pipeline.yml`
  （与 `paper-explain-pipeline.defaults.yml` 深合并，省略键取默认）。
- **文档**：新文档先进 `docs/README.md` 地图；一次性产出进 `docs/reports/`（冻结），
  旧文档移 `docs/.archived/<date>-<原因>/`。
