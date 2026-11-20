# operations.md —— 使用运维手册

> **受众**：运维（本机日常操作）。
> **回答**：日常怎么跑、改了东西怎么生效、出事怎么办？
> 用法参考见 [query.md](query.md)；链路机制见 [pipelines.md](pipelines.md)。

## 一、日常命令速查

```bash
# 开发循环（改代码后）
uv run pytest                                     # 测试（证明没坏）
./scripts/check_code_quality.sh                   # 全量质量门禁
uv run ruff check --fix src/ask_llm && uv run ruff format src/ask_llm

# 跑一次付费批量任务前的三步
uv run ask-llm trans doc.md --dry-run             # ① 估算 chunk/token/费用（零网络）
uv run ask-llm config test                        # ② 探活密钥与连通
uv run ask-llm trans doc.md --report report.json  # ③ 带 report 跑，出事可归因

# 事后
uv run ask-llm diagnose report.json               # 失败模式与成本归因
uv run ask-llm trans doc.md --resume              # 中断后续跑（已完成任务自动跳过）

# 配置体检
uv run ask-llm config show && uv run ask-llm config test
```

## 二、服务与改动生效矩阵（本篇灵魂）

本项目无守护进程；CLI 每次运行重新加载，多数改动**无需任何生效动作**。

| 改了什么 | 需要做什么 |
|---|---|
| `src/ask_llm/**` 源码 | 无（editable 安装）；重开运行中的会话即可 |
| `prompts/**` 模板与管线 YAML | 无（运行时读取） |
| 外部事实源（API-Providers） | 无（mtime 缓存，下次运行自动拾取） |
| `~/.config/ask_llm/*.yml` | 无（每次运行读取） |
| `pyproject.toml` 依赖 | `uv sync --extra dev` 重建环境 |
| 包内置 `default_config.yml`（`src/ask_llm/config/`） | editable 下即时生效；打包发布场景需重装/重发 |
| `src/ask_llm/prompts` symlink 结构 | 重装包数据（`pip install -e .`）；平时不动它 |
| `pyproject.toml` 的 scripts/entry-points | 重装（`pip install -e .`） |
| 版本号 | 改 `src/ask_llm/__init__.py` 的 `__version__`（动态读取）+ CHANGELOG |

## 三、SOP

### SOP-1 批量翻译一本书/一批文档

```bash
export DEEPSEEK_API_KEY=$(cat ~/.secrets/keys/deepseek)      # 密钥不进 shell 历史
uv run ask-llm trans <dir>/ --dry-run                        # 先看费用量级
uv run ask-llm trans <dir>/ -o <out>/ --max-parallel-files 3 --report report.json
# 中断/失败：直接重跑同命令，断点自动续接；归因：
uv run ask-llm diagnose report.json
```

坑位：CJK 场景 token 计数是近似值（cl100k），dry-run 费用 ×0.9–1.1 区间看；
限流 429 多发时调低 `translation.threads` 或 `batch.threads`，不要绕过限流器。

### SOP-2 论文解读

```bash
uv run ask-llm paper -i paper.md --dry-run        # 预览切出的 section 与 token
uv run ask-llm paper -i paper.md --run all -j 8 --report report.json
# 产物在 <input_dir>/explain/，按文档顺序编号；中断后 --resume 续跑
```

坑位：`full` 任务默认走 reasoner 模型且 max_tokens 顶到模型上限，比 sections 贵；
标题没被识别会落到 `section-generic.md`——先改 `prompts/paper-explain-pipeline.yml`
的 heading_match 别名，不改 Python。

### SOP-3 本地模型（Ollama）

```bash
uv run ask-llm ask "你是谁？" --provider ollama --model qwen3.6
uv run ask-llm format doc.md --type body --provider ollama --model qwen3.5:0.8b --body-concurrency 1
```

坑位：本地推理先预热模型、并发压到 1–2，否则排队比云端还慢。

### SOP-4 质量门禁与提交

```bash
git config core.hooksPath .githooks          # 每个 clone 一次（gitleaks 密钥扫描）
./scripts/check_code_quality.sh
git commit -m "feat: ..."                    # conventional commits
```

## 四、故障速查表（每次真实排障后沉淀新条目）

| 症状 | 处置 |
|---|---|
| `bad interpreter: .../60_Scripts/ai/ask_llm/.venv/bin/python3`（2026-11-20 实测：目录搬迁 `ai/ask_llm` → `projects/ask_llm` 后，venv 内 console-script shebang 指向已不存在的旧路径） | `uv sync --extra dev --reinstall` 重装并重生成脚本（实测普通 `uv sync` 认为包已装好、**不重写**坏脚本）；日常一律 `uv run`，遇到怪异 `ModuleNotFoundError` 先查 `head -1 .venv/bin/<script>` 是否旧 shebang |
| 报错列出全部可用 provider（无静默兜底设计所致） | 正常行为：设置默认（`config.yml` 的 `default_provider`/`default_instance` 或 `ASK_LLM_DEFAULT_PROVIDER`） |
| 鉴权/内容类错误不重试、任务直接 FAILED | 设计如此（付费保护）：修密钥/输入后 `--resume` 重跑 |
| 限流 429 频发 | 调低并发（`translation.threads` / `batch.threads`）或在事实源调该 (provider,model) 的 `rate_limits.burst_size`；勿绕过 `GlobalRateLimiter` |
| paper 章节落进 `extra:*-generic` 文件 | heading 未匹配：在 `prompts/paper-explain-pipeline.yml` 的 `heading_match` 加别名；或 `--sections` 显式指定强制跑 |
| `pytest --cov` 全量跑 20 分钟以上不出结果、CPU 近乎为零（2026-11-20 实测） | 元凶是 `--cov` × `tests/benchmarks` 组合：裸 `uv run pytest` 96s（846 全过），`--cov` 排除 benchmarks 95s（841 过、82% 覆盖）；质量脚本已永久加 `--ignore=tests/benchmarks`，手工跑覆盖率也带上它 |
| dry-run 费用与实付有偏差 | token 计数为 cl100k 近似（CJK 偏差）＋安全系数兜底；按 ±10% 预算 |
| 中断后重跑从头开始 | 检查断点文件是否被手动删除；断点在运行目录，干净成功后自动 unlink，属正常 |
| `config.yml` 报目录不存在 | `providers_dir` 显式配置的路径必须真实存在（不静默忽略）；用 `ASK_LLM_PROVIDERS_DIR` 或删除该行回内置默认 |

## 五、备份与安全

- **密钥**：只存 `~/.secrets/keys/`，经环境变量注入（`key_env` 登记在事实源 provider.yml）；
  任何密钥值不得写入本仓库文件、日志或 report.json——泄露即视为暴露，须轮换。
- **备份对象**：`~/.config/ask_llm/`（两份用户配置，可随时由 `config init` 再生，低价值）；
  执行报告与 checkpoint 是运行时产物，不备份；真正要备份的是外部事实源仓库
  （API-Providers，有自己的 git）。
- **本仓库红线**：`.gitignore` 已排除密钥类、`config.yml` 符号链接、本地测试输入
  （`examples/test_*.md`）、`uv.lock`；提交前确保 githooks 已启用（SOP-4）。
