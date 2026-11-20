# architecture.md —— 架构设计手册

> **受众**：开发者。**改代码前先读**。
> **回答**：系统为什么这样设计？分层依据与关键决策是什么？
> 操作命令见 [AGENTS.md](../AGENTS.md)；链路细节见 [pipelines.md](pipelines.md)；
> 规则权威见 [../CONVENTIONS.md](../CONVENTIONS.md)。

## 一、总览

```
                     ┌────────────────────────────────────────────┐
 事实源（外部仓库）──►│ cli（typer）                                │
 API-Providers/      │  session 引导：load → resolve → key gate    │
 providers/          │  → preflight 探活                           │
                     └───────────────┬────────────────────────────┘
                                     ▼
                     ┌────────────────────────────────────────────┐
                     │ services（跨域胶水：ask / dry-run）          │
                     └───────────────┬────────────────────────────┘
                                     ▼
   translation ─┐   ┌── mdformat ──┐
                ├───┤              ├────► batch（任务机制：processor/checkpoint/report）
   paper ───────┘   └── (batch 任务) ┘           │
                                                 ▼
                     ┌────────────────────────────────────────────┐
                     │ engine（TaskExecutor → 限流 → litellm 适配器）│
                     └───────┬───────────────────────┬────────────┘
                             ▼                       ▼
                        core（内核脊柱：      utils（engine_facade ★
                        models/markdown/     唯一 litellm 接缝、限流器、
                        splitter/checkpoint） 计价、preflight、token 计数）
                             ▲
                        config（叶层：fact_source / loader / unified_config / context）
```

## 二、模块地图

| 模块 | 一句话职责 |
|---|---|
| `cli/app.py` + `cli/commands/` | 每命令一模块的薄适配层；`cli/session.py` 统一引导；`cli/options.py` 共享 Annotated 选项 |
| `services/` | 跨域胶水：`ask_service`（单请求）、`dry_run`（batch/trans/format 共用的估费） |
| `translation/` | 翻译域：`service` 聚合器 + `text_file`/`notebook_file` 协作者；无损重组（`chunk_balance`） |
| `mdformat/` | 格式化域：`chunked_llm_job` 共享骨架 + heading/body 两条管线；checkpoint v2 无损续跑 |
| `paper/` | 解读域：`pipeline.py`（YAML 领域模型）→ `explain.py`（切分与任务构建）→ `service.py` |
| `batch/` | 四线共用的任务机制：`processor.py`（重试门控 + 池宽）、`command_runner.py`（断点生命周期）、`execution_report.py`、`loader.py`（严格 YAML 校验）、`exporter.py`（流式导出） |
| `engine/` | 执行引擎 + 执行词汇表：`task_executor.py`（单次尝试）、`concurrent.py`（有界重试调度）、`provider_adapter.py`（litellm）、`error_keywords.py`（错误分类权威表）、`progress_presenter.py`、`chat.py` |
| `core/` | 内核脊柱：`models`、`protocols`、`markdown_structure`（单遍解析）、`binary_splitter`（预算切分）、`checkpoint`（原子写基类）、`text_splitter` |
| `config/` | 叶层：`fact_source`（直读外部事实源）、`loader`/`merge`/`env`（`${VAR}` 替换）、`unified_config`、`user_config`（三行选型）、`context`（服务定位器） |
| `utils/` | 基础设施：`engine_facade`（★唯一 litellm 接缝）、`provider_cache`、`rate_limiter`（按 (provider,model) 令牌桶）、`preflight`、`api_key_gate`、`model_limits`（DeepSeek max_tokens 上限）、`token_counter`、`pricing`、`prompt_resolver`（`@` 前缀）、`console` |

分层规则与 import 边界的**机器可读权威**是 `tests/test_layering.py`；
text 版不变式见 [../CONVENTIONS.md](../CONVENTIONS.md) §三。

## 三、核心数据模型（作用一览，全定义见代码）

| 模型 | 位置 | 作用 |
|---|---|---|
| `ChatMessage` / `ChatHistory` | `core/models.py` | 消息与会话（chat 命令的 /save /resume 载体） |
| `BatchTask` / `BatchResult` / `TaskStatus` / `ModelConfig` | `engine/task_models.py` | 执行词汇表：一切 LLM 尝试的类型承载；`task_kind` 区分 translation / paper_explain / format |
| `UnifiedConfig` | `config/unified_config.py` | 单一配置对象（providers + 各行为节），节定义见此文件 |
| `ProviderConfig` | `config/models.py` | provider 运行时形状（保持 config 为叶层） |
| `PaperPipeline` | `paper/pipeline.py` | 管线领域模型：heading_match / section_prompts / section_combos / full_prompts |
| `TokenBudget` | `core/binary_splitter.py` | 预算切分（安全系数 + prompt_overhead） |
| checkpoint 各实现 | `core/checkpoint.py`（原子基类）、`batch/checkpoint.py`、`mdformat/checkpoint.py`（v2 无损） | 断点续跑 |

## 四、配置拓扑（为什么这样设计）

两层拆分的原因：**选型**（用哪个 provider/instance，每人不同、随时换）与
**行为**（并发、预算、prompt 路径，项目级覆盖）变化频率不同，故分置两文件：

- `~/.config/ask_llm/config.yml`（选型，见 [config.example.yml](config.example.yml)）
- `default_config.yml`（行为覆盖，见 [default_config.example.yml](default_config.example.yml)）

**合并顺序**（低 → 高）：包内置 default_config.yml < 事实源 catalog <
用户 default_config.yml < config.yml < `ASK_LLM_*` 环境变量 < CLI 参数。

**解析链无静默兜底**（设计决策，不得回退）：provider 缺省 → 报错并列出可选项；
model 缺省 → provider models[0] 并打 INFO。事实源直读（mtime 缓存），无生成目录文件。

**max_tokens 收口**：CLI 申请值取 `min(paper.max_output_tokens, 事实源 max_output.maximum,
model_limits 上限)`——上限唯一权威在 `utils/model_limits.py` 与事实源，文档不复述数值。

## 五、执行引擎（为什么缓存能命中、重试为何不烧钱）

- **单管线归拢**：trans / format / paper / batch 全部经 `GlobalBatchProcessor` →
  `TaskExecutor`；`BoundedRetryRunner` 是唯一重试调度器（单队列 + 重试堆 + SIGINT）。
- **限流**：`utils/rate_limiter.py` 按 (provider, model) 令牌桶；processor 把线程池宽
  收窄到各任务最小 `burst_size`，worker 不空等令牌。
- **适配器缓存**：`utils/provider_cache.py` 进程级 LRU，HTTP client 复用（命中机制：
  以 ProviderConfig 为键）；每任务仍持有独立 provider 客户端实例引用。
- **重试门控**：`engine/error_keywords.py` 是 (keyword → category, transient) 唯一权威表；
  鉴权/内容类终态错误不重试，瞬时错误（限流/网络）指数退避重试——付费保护的根。
- **preflight**：`utils/preflight.py` 在付费运行前对将用的 provider/model 发极小探活请求，
  失败时交互式 continue/exit 门。

## 六、关键设计决策表

> 新决策追加行；被推翻的决策划掉并指向 reports 论证。标注 ★ 的**不得回退**。

| 决策 | 内容 | 论证 |
|---|---|---|
| ★ litellm 适配后端（2.27.0） | 删除第一方 llm-api-engine，改 `engine/provider_adapter.py` 薄封装 litellm；litellm 只在 `utils/engine_facade` 懒加载 | CHANGELOG 2.27.0 |
| ★ 事实源直读（2.28.0） | 删除 providers.yml 生成目录机制，`config/fact_source.py` 直读 API-Providers；ask-llm 的"模型"== 事实源 instance | git f374ac6 |
| ★ 单一执行管线（2.26.0 R1） | format 路径收编进 TaskExecutor；四线共用 batch 任务机制；删除 fallback 堆栈 | [reports/2026-07-19-architecture-review-v2.md](reports/2026-07-19-architecture-review-v2.md) |
| ★ 无静默兜底配置 | 所有回退显式打 INFO，缺省缺失报错列出选项 | 同上评审 §0.4 |
| 服务可打印、不碰 typer（2.26 决策） | services MAY 经 `utils.console` 打印；MUST NOT import typer/click，MUST 返回结构化结果 | CONVENTIONS §三 |
| prompts symlink | 包数据经 `src/ask_llm/prompts → ../prompts` symlink 打包；模板运行时读取，改动免重装 | pyproject package-data |
| 分层守卫测试化 | import 方向写成 `tests/test_layering.py` 机器可查表，每条规则源于真实事故 | test 文件头注释 |
| checkpoint 原子写 | tmp + `os.replace`，成功才 unlink；format 用 v2（original_text + chunk_spans 无损续跑） | `core/checkpoint.py` docstring |
| 翻译无损重组（2.26 R4） | chunk 经 `position-aware joiner` + `chunk_balance` 回 BinarySplitter，杜绝栅栏腐蚀/断代码块 | 评审 §0.3，CHANGELOG 2.26.0 |
