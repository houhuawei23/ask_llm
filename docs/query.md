# query.md —— CLI 使用参考

> **受众**：使用者（人 + agent）。
> **回答**：怎么用 CLI 拿到结果？输出在哪？
> 参数级细节一律以 `ask-llm <command> --help` 为准（本文不复述）；机制见
> [pipelines.md](pipelines.md)，排障见 [operations.md](operations.md)。
> 约定：下文 `ask-llm` 在项目内即 `uv run ask-llm`；全局安装（`uv tool install .`）后可直接调用。

## 一、途径选择表

| 想做什么 | 用哪条 | 适合场景 |
|---|---|---|
| 快速问一个问题 / 处理一段文本 | `ask` | 一次性请求，stdin/文件/直串皆可 |
| 多轮讨论、带历史地迭代 | `chat` | 终端会话，可 /save /resume |
| 把文件/目录翻成中文 | `trans` | .md/.txt/.ipynb，目录与 glob、断点续跑 |
| 修 Markdown 结构（标题层级、正文格式） | `format` | `--type title` / `--type body`，可 `--inplace` |
| 逐节解读论文 | `paper` | 单 .md 或 arxiv2md-beta 目录，产物进 `explain/` |
| 跑一批预定义任务 | `batch` | YAML 配置驱动，JSON 结果导出 |
| 归因一次失败的运行 | `diagnose` | 读 `--report` 产物，输出失败模式与成本 |

## 二、各途径最小示例（可直接运行）

```bash
# ask：最小请求；--dry-run 先看 prompt 与 token（零网络）
ask-llm ask "Translate to Chinese: Hello world"
ask-llm ask input.txt --system "You are a pirate." --include-reasoning
ask-llm ask input.md --dry-run

# chat：交互会话（斜杠命令 /save /resume /search /export 在会话内使用）
ask-llm chat -i context.txt -s "You are a helpful assistant"

# trans：文件 / 目录 / glob；术语表保持术语一致
ask-llm trans document.md
ask-llm trans <dir>/ -o translated/ --max-parallel-files 5
ask-llm trans paper.md --glossary glossary.yml

# format：标题层级 / 正文两种类型
ask-llm format doc.md --type title
ask-llm format <dir>/ --type body --inplace --resume doc.md.body_checkpoint.json

# paper：论文解读；产物在 <input_dir>/explain/（按文档顺序编号）
ask-llm paper -i paper.md --run all
ask-llm paper -i <arxiv2md-dir>/ --run sections -j 8

# batch：YAML 批量任务
ask-llm batch config.yml -o results.json -f json --threads 10

# diagnose：读执行报告
ask-llm diagnose report.json
```

## 三、横切约定（跨命令一致）

- **provider/model 选择链**：CLI `--provider/--model` > `ASK_LLM_DEFAULT_PROVIDER` /
  `ASK_LLM_DEFAULT_MODEL` > `~/.config/ask_llm/config.yml`（`default_provider` /
  `default_instance`）> provider models[0]（打 INFO）。无默认时报错并列出可选项。
- **模型名 == 事实源 instance 名**：可选值见事实源 `instances/*.yml`（`targets` 含
  ask-llm），不在本仓库登记；`ask-llm config show` 看当前生效值。
- **付费保护**：所有任务型命令都有 `--dry-run`（零网络估算）与 `--report report.json`
  （结构化报告，`diagnose` 消费）；中断用同命令 `--resume` 续跑。
- **输出位置**：trans → `-o` 指定或原文件旁；format → `--inplace` 或加后缀；
  paper → `<input_dir>/explain/`；batch → `-o` 指定（默认 JSON）。
- **密钥**：环境变量（名字见事实源 provider.yml `key_env`，如 `DEEPSEEK_API_KEY`）；
  Ollama 无需密钥。
- **日志**：全局 `--log-format json` 输出机器可读日志；`--quiet` 压非错误输出。
- **兼容策略**：checkpoint/报告格式变更时保证旧断点能被识别或明确报错拒绝，
  不静默丢弃（release 细节见 CHANGELOG）。
