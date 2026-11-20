# pipelines.md —— 数据/业务流程手册

> **受众**：开发 + 运维。
> **回答**：数据从哪来、经过什么加工、质量怎么把守、想加东西从哪进？
> 设计原因见 [architecture.md](architecture.md)；日常运行与排障见 [operations.md](operations.md)；
> 各命令参数见 `ask-llm <command> --help`。

## 一、总图

```
输入 ──► 切分/组任务 ──► BatchTask 列表 ──► GlobalBatchProcessor ──► engine.TaskExecutor ──► provider API
              │                │                  (重试门控/池宽/限流)      (单次尝试/流式/用量)
              │                │
              │                ├─ checkpoint.json（断点；干净成功后 unlink）
              │                ├─ --dry-run：零网络，只估 chunk/token/费用
              │                └─ --report report.json ──► ask-llm diagnose（事后归因）
              ▼
输出：译文文件 / 格式化文档 / explain/*.md / results.json（流式 iterencode 导出）
```

四条业务链（trans / format / paper / batch）共用同一任务机制与执行引擎；
幂等性：断点续跑保证重入安全（已完成任务被 resume 过滤器跳过）。

## 二、各链路阶段表

### trans（翻译）

| 阶段 | 命令/入口 | 语义 |
|---|---|---|
| 路径发现 | `translation/path_resolver.py` | 文件/目录/glob → 输入清单（含 .ipynb） |
| 引导 | `cli/session.py` | 配置 → 选型 → 密钥门 → preflight |
| 切分 | `core/markdown_structure` + `binary_splitter` | 预算切 chunk（保护代码栅栏/frontmatter） |
| 重组 | `translation/chunk_balance.py` | chunk 再平衡，position-aware joiner 无损拼回 |
| 执行 | `GlobalBatchProcessor.process_global_tasks` | 每任务独立 provider 客户端 + Rich 进度 |
| 落盘 | `translation/exporter.py` | 写译文文件 |

时序耦合：`--resume` 断点文件在**运行目录**，干净成功后自动删除；残留断点文件下次运行自动续接。

### format（标题/正文格式化）

| 阶段 | 入口 | 语义 |
|---|---|---|
| 分派 | `mdformat/pipeline.py` | `--type title` → heading_formatter（带上下文标题批处理）；`--type body` → body_formatter（frontmatter 先剥离） |
| 任务构建 | `mdformat/chunked_llm_job.py` | 合成 BatchTask（task_kind=format），经 FormatEngine 接缝走 TaskExecutor |
| 续跑 | `mdformat/checkpoint.py`（v2） | original_text + chunk_spans，保证无损 resume |
| 落盘 | `--inplace` 或加后缀写回 | |

### paper（论文解读）

| 阶段 | 入口 | 语义 |
|---|---|---|
| 输入识别 | `paper/explain.py` | 单 .md 按 `##` 切节；或 arxiv2md-beta 目录（paper.yml + References/Appendix sidecar） |
| 管线装配 | `paper/pipeline.py` | 读 `prompts/paper-explain-pipeline.yml`（与 `.defaults.yml` 深合并：省略键取默认） |
| 任务构建 | heading_match 别名表 → section_prompts / section_combos / full_prompts 展开任务 | 任务键如 `abstract:<stem>`、`combo:<id>:<stem>` |
| 执行 | 同 trans 的全局任务管线 | `paper.concurrency` 控制；`full` 任务默认用 `paper.full_model` |
| 落盘 | `<input_dir>/explain/` | 按文档顺序编号：`0-meta.explain.md`、`N-full-<stem>.explain.md`；含说明块前言；推理内容写入「推理过程（思维链）」节 |

### batch（YAML 批量任务）

| 阶段 | 入口 | 语义 |
|---|---|---|
| 加载 | `batch/loader.py` | 严格校验的 YAML（prompt-content-pairs 等 mode） |
| 执行 | `batch/service.py` → `run_global_batch_tasks` | 同上；`batch.threads` 控制并发 |
| 导出 | `batch/exporter.py` | `-o results.json -f json`，流式 iterencode |

### ask / chat（单请求与交互）

不走批量管线：`services/ask_service.py` 直接构造单请求（含流式 `iter_stream`）；
`engine/chat.py` 维护会话（/save /resume /search /export）。

## 三、公共机制（跨链路）

| 机制 | 入口 | 行为 |
|---|---|---|
| 断点生命周期 | `batch/command_runner.run_with_checkpoint` | resume 过滤 → 运行 → 合并 → 保存 → 干净成功 unlink |
| dry-run | `services/dry_run.py` | 零网络估算 chunk/请求数/token/费用；四链都有 `--dry-run` |
| 执行报告 | `batch/execution_report.export_execution_report` | `--report report.json`；`ask-llm diagnose` 读回归因 |
| preflight 门 | `utils/preflight.py` | 付费运行前探活；失败交互 continue/exit |
| 重试门控 | `engine/error_keywords.py` | 终态错误（鉴权/内容）不重试；瞬时错误退避重试 |
| 限流 | `utils/rate_limiter.py` | 按 (provider, model) 令牌桶；池宽收窄到最小 burst_size |

## 四、质量门禁表

| 门禁 | 检查内容 | 豁免规则 |
|---|---|---|
| `tests/test_layering.py` | import 分层方向 + 两条特批边仍在使用 | 无（改表须过 [../CONVENTIONS.md](../CONVENTIONS.md) §三） |
| `tests/conftest.py` autouse 隔离 | 测试不读真实事实源/真实 HOME | 自定义目录测试显式 monkeypatch |
| 集成测试 fake 适配器 | 执行链 e2e 不真调 API（mock `create_engine_adapter`） | 无 |
| `pyproject [tool.mypy]` | 类型检查（CLI 模块强制全注解） | 见 overrides（tiktoken 等缺 stub） |
| ruff / pydocstyle | 风格与 Google docstring | per-file-ignores（中文全角标点文件） |
| bandit / safety | 安全扫描 / 依赖漏洞 | `[tool.bandit]` skips（B101 测试断言） |
| `.githooks` pre-commit | gitleaks 密钥扫描（未装则正则兜底） | 需一次性 `git config core.hooksPath .githooks` |
| 一键入口 | `./scripts/check_code_quality.sh` | — |

原则：不以 PASS 掩盖已知缺口——发现缺陷先修或建 issue，不给检查加豁免了事。

## 五、扩展点表（想加什么 → 怎么做）

| 想加什么 | 做法 |
|---|---|
| 新 CLI 命令 | `cli/commands/` 新模块 → `app.py` 注册；逻辑放 `services/`（不 import typer，返回结构化结果）；测试进 `tests/unit/` |
| 新 provider / 模型 | **零代码改动**：在外部事实源（API-Providers 仓库）登记 provider/model card/instance，下次运行自动拾取 |
| paper 新章节模板 | 模板放 `prompts/paper/`；在 `prompts/paper-explain-pipeline.yml` 注册（heading 别名 / section_prompts / section_combos / full_prompts） |
| 新格式化类型 | `mdformat/` 加 formatter（复用 `chunked_llm_job` 骨架），`pipeline.py` 分派 |
| 新错误重试分类 | `engine/error_keywords.py` 规则表加行（唯一权威，勿在别处散写关键字匹配） |
| 新配置节 | `config/unified_config.py` 加模型 + `default_config.example.yml` 加注释示例；解析不得静默兜底 |
| 新导出格式 | `utils/export_formats.py` 扩展表（单一扩展名映射处） |
