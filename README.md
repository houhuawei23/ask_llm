# Ask LLM

多 LLM API 的命令行统一入口：翻译、批量任务、Markdown 格式化、论文解读，
共享一套执行引擎（重试 / 限流 / 限并发 / 断点续跑 / dry-run 估费 / 执行报告）。

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**不做什么**：不做服务端/守护进程（纯本地 CLI）；不管 provider 数据（端点/模型/价格
全部来自外部事实源，本仓库零登记）；不做对话 UI（`chat` 是终端会话）。

## 架构总图

```
 provider.yml + instances + models          事实源（API-Providers，外部仓库）
        │ (config/fact_source.py 直读)                │
        ▼                                             ▼
 ┌──────────────────── CLI（typer：ask/chat/trans/batch/format/paper/config/diagnose）┐
 │   引导：加载配置 → 解析 provider/model → 密钥门 → preflight 探活（付费运行前）       │
 └───────────────────────────────────┬───────────────────────────────────────────────┘
                                     ▼
        域管线（translation / mdformat / paper / batch）── services（ask / dry-run 胶水）
             │  切分 → BatchTask（重试门控、checkpoint、dry-run、--report）
             ▼
        执行引擎（engine：TaskExecutor → 限流 → litellm 适配器 → provider API）
             │  结果 / 断点 / 执行报告
             ▼
        产物：译文 / 格式化文档 / explain/*.md / results.json / report.json（→ diagnose）
```

- **一条管线**：四条业务线（trans / format / paper / batch）最终都归拢到
  `GlobalBatchProcessor` → `TaskExecutor`，重试、限流、进度只有一份实现。
- **事实源在外**：provider/instance/价格由 `config/fact_source.py` 直读
  `~/workspace/90_System/API-Providers/providers/`，本仓库无 provider 登记。
- **付费保护**：`--dry-run` 零网络估费；preflight 探活门；断点（checkpoint）续跑；
  终态错误（鉴权/内容违规）不重试，不烧预算。
- **可观测**：`--report report.json` 导出结构化执行报告，`ask-llm diagnose` 归因。
- **配置双层**：`config.yml`（用哪个 provider/instance，三行）+
  `default_config.yml`（行为覆盖），合并顺序见 [docs/architecture.md](docs/architecture.md)。

## 结构树

```
ask_llm/
├── prompts/              # ★ Prompt 模板（paper/ 管线、md-*-format、trans）——src 内为 symlink
├── src/ask_llm/          # 主包
│   ├── cli/              # Typer CLI（app + commands/ + session 引导 + errors）
│   ├── services/         # 跨域胶水（ask / dry-run）
│   ├── translation/      # 翻译域
│   ├── mdformat/         # Markdown 格式化域（title/body）
│   ├── paper/            # 论文解读域（prompts/paper 管线）
│   ├── batch/            # 批量任务机制（processor / checkpoint / report，四线共用）
│   ├── engine/           # 执行引擎（TaskExecutor / 限流重试 / litellm 适配器）
│   ├── core/             # 内核脊柱（models / markdown 解析 / 切分 / checkpoint 基类）
│   ├── config/           # 配置（fact_source / loader / unified_config / context）
│   └── utils/            # 基础设施（engine_facade ★唯一 litellm 接缝 / 限流 / 计价 / preflight）
├── tests/                # unit / integration；test_layering.py ★分层守卫
├── docs/                 # 文档（入口 docs/README.md）
├── CONVENTIONS.md        # ★ 唯一权威规范（冲突以它为准）
└── scripts/check_code_quality.sh  # 质量检查一键入口
```

## 快速开始

```bash
# 1) 安装：uv 是默认工作流（同步 .venv 并以 editable 安装本项目）
uv sync --extra dev
uv run ask-llm --version           # 项目内一律 uv run 前缀
# 可选：把 CLI 装为全局命令（任意目录可用）
uv tool install .

# 2) 配置：API 密钥走环境变量，默认选择写 ~/.config/ask_llm/config.yml
export DEEPSEEK_API_KEY=sk-...
uv run ask-llm config init         # 生成 ~/.config/ask_llm/{config.yml, default_config.yml}
uv run ask-llm config show && uv run ask-llm config test

# 3) 最小运行
uv run ask-llm ask "Translate to Chinese: Hello world"
uv run ask-llm ask input.md --dry-run   # 先看 prompt 与 token 估算，零网络
```

优先级：CLI `--provider/--model` > `ASK_LLM_*` 环境变量 > `config.yml`；
事实源目录用 `ASK_LLM_PROVIDERS_DIR` 覆盖。示例模板见
[docs/config.example.yml](docs/config.example.yml)、[docs/default_config.example.yml](docs/default_config.example.yml)。

## 命令速览

| 想做什么 | 命令 |
|---|---|
| 一次性提问（含 `--system` / `--include-reasoning` / `--dry-run`） | `ask-llm ask [INPUT]` |
| 多轮终端会话（`/save` `/resume` `/search` `/export`） | `ask-llm chat` |
| 翻译文件/目录/glob（术语表、断点续跑） | `ask-llm trans [FILES...]` |
| Markdown 标题层级 / 正文格式化（`--type title|body`） | `ask-llm format [FILES...]` |
| 论文逐节解读（输出 `./explain/`） | `ask-llm paper -i PATH` |
| YAML 批量任务 | `ask-llm batch CONFIG` |
| 归因一次失败运行 | `ask-llm diagnose REPORT` |

参数与选项一律以 `ask-llm <command> --help` 为准，本文不复述。

## 文档地图

| 想做什么 | 看哪篇 |
|---|---|
| 上手某个命令、查输出位置 | [docs/query.md](docs/query.md) |
| 理解分层/设计决策（改代码前） | [docs/architecture.md](docs/architecture.md) |
| 理解数据管线、质量门禁、扩展点 | [docs/pipelines.md](docs/pipelines.md) |
| 日常跑任务、出事排障 | [docs/operations.md](docs/operations.md) |
| 规则与禁区 | [CONVENTIONS.md](CONVENTIONS.md) |
| AI 协作入口 | [AGENTS.md](AGENTS.md) |

总入口：[docs/README.md](docs/README.md)。

## 约定速记

1. 分层 import 方向由 `tests/test_layering.py` 强制；域包互不依赖（两条特批边除外）。
2. Provider 数据只在外部事实源登记，仓库内不建 provider 目录文件。
3. 密钥只经环境变量；提交前开启 `git config core.hooksPath .githooks`（gitleaks 扫描）。
4. 新增配置解析不得引入静默兜底：回退必须打 INFO，缺省缺失必须报错列出可选项。
5. 提交信息用 conventional commits；质量门禁统一跑 `./scripts/check_code_quality.sh`。

细则见 [CONVENTIONS.md](CONVENTIONS.md)。发布与版本历史见 [CHANGELOG.md](CHANGELOG.md)。
