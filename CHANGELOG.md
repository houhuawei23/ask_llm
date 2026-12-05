# Changelog

## Unreleased

### Changed

- **翻译提示词术语口径**：`prompts/tech-paper-trans-compact.md` 把旧的「术语、专有名词统一标注 `中文译名（英文原名）`」拆为四类：学科领域术语每次出现都写 `中文（英文原文）`（英文原文照抄，不改大小写 / 单复数 / 连字符）；专有名词只保留英文；惯用缩写沿用原文、不额外补写；普通词与公式 / 引用 / 链接不标注。同步改写译文示例，去掉旧示例中原文没有的 `AGI` 缩写与非重点加粗。

## 2.28.1 (2026-11-26)

修复大块翻译的随机「中部漏译」：非空响应中出现整节标题与正文缺失时，此前工具仍报
success、checkpoint 记为 SUCCESS，`--resume` 永久跳过坏块。本次加三道离线校验闸门并
下调默认块大小，全程不调用付费 API。

### Fixed

- **逐块结构指纹校验**：新增纯函数模块 `core/structure_fingerprint.py`，比较源块与译文的
  标题数（行首 `^#{1,6}\s`）、未转义 `$` / `$$` 定界符对数与 `![` 图片链接数；代码围栏、
  行内代码与 `\$` 转义已排除以避误报。译文任一计数低于源计数时 loguru 输出含 chunk id 与
  三类源/译计数的 warning，导出时该块回退原文，不再静默交付半截译文。
- **校验早于 checkpoint 合并**：`run_with_checkpoint` 新增 `validate_result` 前置钩子，在
  `_on_result` 中先校验再 `checkpoint.merge()`；结构损失的结果被降为 FAILED，
  `--resume` 会重跑而非跳过。翻译管线额外在导出时做第二遍校验（覆盖 resume /
  all-previously-completed / JSON 导出）。
- **job / CLI 状态如实反映**：结构损失与失败分块一并计入 `TranslationJobResult.partial`，
  `success=False`，会话计入 `failed_files`，CLI 退出码非 0。
- **默认块大小回调**：包内置 `translation.max_chunk_tokens` 由 10000 降回 6000（2.24.1
  之前的值），降低单次请求出现「lost in the middle」的概率；schema 与 docs 中更保守的
  2400 默认值不变。
- **提示词逐标题对齐**：`prompts/tech-paper-trans-compact.md` 明确要求先核对源块全部标题
  清单（内部检查、不输出清单），再逐节翻译，不得省略任何标题或正文，特别强调块中部。

### Tests

- 新增离线单测覆盖中间标题缺失识别、代码围栏/表格/转义/图片不误报、导出 warning 与原文
  回退、job 标 partial、校验顺序早于 checkpoint merge、配置默认值；新增 CLI 集成测试验证
  漏译时退出码非 0。全量 `uv run pytest` 通过。

## 2.28.0 (unreleased)

合并 upstream 的 2.26.0（架构重构、fallback 栈删除）与 2.27.0（litellm 迁移）
之后，把 2.25.0 的"运行前 API 预检 + 重试全程可见"重新落到重构后的四管线骨架
之上；DeepSeek 门控元数据改读运行时 `providers.yml`，彻底消除"换个目录运行
`ask-llm trans` 就卡死"的工作目录依赖。

### Added

- **运行前 API 预检**：trans / paper / format 在花费任何 token 之前，对实际会
  用到的 (provider, model) 做一次微型真实调用（~10 tokens，探测超时 10s）并
  打印结果表。失败时交互 TTY 询问继续/退出（默认退出）；非交互 / `--quiet`
  警告后继续。可用 `--no-preflight` 或 `general.preflight_check: false`
  （env: `ASK_LLM_GENERAL_PREFLIGHT_CHECK`）关闭。batch 沿用既有
  `--skip-validation`（现同样受该配置开关控制），并修复其误杀 ollama 等免 key
  provider 的问题。探测逻辑在 `utils/preflight.py`（batch 校验与 CLI 预检共用）。
- **重试实时汇报**：重试调度日志 DEBUG → WARNING，含任务号、第几次尝试、失败
  类别/原因（截断 120 字符）与退避秒数；worker 进度条在重试期间显示
  `↻ 第k/N次失败, 将重试: <原因>`，重发后显示 `Processing...(第k次尝试)`，
  不再出现误导性的 "✗ Failed 100%" 冻结标签。
- **部分失败 resume 提示**：trans 部分 chunk 失败（非中断）时明确打印
  checkpoint 路径与 `--resume` 用法；notebook 失败时如实说明暂不支持 --resume。
- **配置来源可见性**：新增两条 INFO 日志——`Provider runtime config
  (providers.yml) loaded from: <路径>` 与 `Resolved provider/model:
  <provider>/<model>`。pricing 与 runtime 配置走不同搜索链，此前只有 pricing
  打印路径，极易误导。

### Changed

- **预检只探测实际使用的端点**：2.26 删除了 fallback 栈与 `--fallback` 标记，
  预检随之去掉了 fallback 链探测；paper 在 `--run full/all` 时仍追加
  `full_model`（未配置则回退 `PaperConfig().full_model`，与 PaperService 的解析
  完全一致）。
- **batch 校验与 CLI 预检同一实现**：`batch_service._validate_models` 改为调用
  `utils/preflight.check_provider_pair`（`config_manager` 为唯一配置来源，仍不做
  任何 manager 变更）。
- **DeepSeek 门控读运行时目录**：`provider_adapter._deepseek_model_entry` 改用
  `runtime_providers_yml_paths()`（排除 cwd）——cwd 里一份不相干的
  `providers.yml` 不能再把 `reasoning: false` 挡住、重新打开 thinking。
- **`TaskExecutor`** 同时接受注入的 `rate_limiter`（2.26 的显式注入）与
  `max_retries`（2.25 的重试感知进度标签）；进度条的重试判定改用
  `error_keywords.is_retryable_error`（`retry_policy` 已随重构删除）。
- **2.25.1 的 `llm_engine` 绑定补丁作废**：2.27.0 已移除 `llm-api-engine`，
  "引擎按 cwd 找 providers.yml" 这个根因不复存在，`bind_engine_providers_yml`
  与 `config.providers_catalog.resolved_runtime_providers_yml` 及其回归测试随
  本次合并删除。

### 行为变更（脚本/CI 需关注）

- **batch 模型校验默认改为可被配置关闭**：`general.preflight_check: false`
  等价于 batch 的 `--skip-validation`；其余命令的预检可用 `--no-preflight`
  逐次跳过。
- **免 key provider（ollama）在 batch 校验中改为真实探测**（此前直接以
  "API key not configured" 拒绝）。
- `BoundedRetryRunner` 的 `on_retry_scheduled` 回调签名从 `(task, result)`
  扩为 `(task, result, backoff_seconds)`。
- `--fallback/--no-fallback` 标记随 fallback 栈删除，trans/paper/batch 不再接受。

## 2.27.0 (2026-09-29)

移除对个人包 `llm-api-engine`（导入名 `llm_engine`）的依赖，LLM 调用改由
litellm（`>=1.63.0,<2.0.0`）+ 自研适配器 `ask_llm.core.provider_adapter` 承担。
上游 llm-engine 仓库 HEAD 已是 v0.3.0 破坏性重写（公开 API 全变），任何新的源码
安装都会装坏本项目——本次迁移同时拆掉了 CI 源码安装这颗定时炸弹。788 测试全绿。

### 行为变更（脚本/CI 需关注）

- **依赖**：`llm-api-engine` 与直接声明 `openai` 均从 pyproject 移除（src 零直接
  openai 导入，litellm 自带）；CI 删除三处 llm-engine 源码安装步骤与
  `LLM_ENGINE_REF` 钉子，`pip install -e ".[dev]"` 即可。
- **错误消息片段逐字保留**：`API authentication failed.` / `API rate limit
  exceeded.` / `API error: …  (model=…, max_tokens=…)` / `API call failed: …` /
  流中 `Stream failed: …`——`error_keywords.py` 分类零改动。
- **DeepSeek 门控不变**：目录 `reasoning: false` ⇒ `extra_body thinking:disabled`
  （litellm 会丢弃顶层 disabled thinking，必须走 extra_body，已实证）；
  `functions.json_output` + 提示词嗅探 ⇒ `response_format json_object`。门控仍在
  适配器构造时按默认模型冻结。
- **Ollama 走 OpenAI 兼容端点**（`openai/` 前缀 + 原 api_base，含 `/v1`），与此前
  线上行为精确一致；litellm 原生 `ollama/` 前缀路由到 `/api/generate`，不采用。
- **llm 调用重试仍归 BoundedRetryRunner**：litellm 侧固定 `num_retries=0`。
- **`engine_facade.EngineConfigView` 删除**（SecretStr 解包移入适配器内部）；facade
  公开 API（`create_engine_adapter` / `load_engine_providers_config`）签名不变。
- base_url 目录回退改走 ask_llm 自有 providers.yml 读取器（仅运行时路径，排除
  cwd——该回退会携带已解析的 API key）。

### Added

- **真实 token usage 优先**：非流式响应带 usage 时，`RequestMetadata` 的
  input/output token 数直接采用 API 上报值（含 DeepSeek cache-hit 计数），无
  usage 时回退本地估算；流式路径维持估算（stream_options 兼容性不齐，不在本次范围）。
- 适配器不再按调用变异共享配置（修复旧引擎按 call 改写 provider config 的线程
  安全隐患），并提供真实 `close()`（适配器缓存回收走第一分支）。

### 内部

- **并发流式修复（litellm#14852 类竞态）**：litellm 1.82.6 的共享缓存 httpx 客户端
  在多线程同步流式冷启动时竞态——首波并发流的 socket 被同伴的清理逻辑关闭，
  `httpcore read` 报 `[Errno 9] Bad file descriptor`（实测 7 并发仅 1/7 成功，重试后
  全过但浪费输入计费与 40-110s）。适配器改为**每次调用传独立 `HTTPHandler`**
  （`client=` 参数透传到 custom_httpx 路径），无共享连接池可竞态——实测 7/7 成功；
  流结束/中止/异常时关闭，litellm 内部结构变动时优雅回退其默认客户端。
  每次调用多一次 TCP+TLS 握手（~0.2s，相对秒级 LLM 调用可忽略）。
- litellm 懒导入：`core/provider_adapter.py::_litellm` 是全库唯一 `import litellm`
  处，导入前设 `LITELLM_LOCAL_MODEL_COST_MAP=True` 避免联网拉取 cost map（实测
  litellm 导入 ~2.6s，不能进 CLI 启动路径）；`suppress_debug_info` 静默升级提示。
- 新增 `tests/unit/test_provider_adapter.py`（模型串映射、参数组装、reasoning
  流/非流提取、usage、门控真值表、错误片段、懒加载、per-call client 生命周期等
  ~70 例）；`test_engine_facade.py` 重写（清除对 `llm_engine.config_loader` 的活引用）。
- **litellm 1.103.0 兼容性实测通过**（隔离 venv + 主环境双验）：异常层级
  （`lit.openai.APIError`、伪 key 仍为 BadRequestError——与 1.82.6 一致）、
  `llms.custom_httpx.HTTPHandler` 内部路径、`client=` 透传、reasoning_content 流式、
  真实 usage、7 并发冷启动（1.103 共享客户端本身已不复现该竞态，per-call client
  保留作为跨版本防护）。全量 794 测试通过，CLI 启动 0.22s 不受影响。

## 2.25.0 (2026-09-23)

三路并行深度审计（核心管线 / 服务+CLI / 配置+测试+项目健康度）后的系统性修复
与增强，分 6 个阶段落地。753 测试全绿。

### 行为变更（脚本/CI 需关注）

- **checkpoint digest 纳入采样参数**（L2）：temperature/top_p/max_tokens 变更
  后旧 checkpoint 会拒绝 resume（digest 不匹配，提示删除后重跑）——这是安全
  失败，避免换参数后静默沿用旧结果。

### Added

- **ask `--max-tokens`**（E1）：单次请求可显式限制补全 token 数。
- **ask `-o` 输出包含 reasoning**（E2）：`--include-reasoning` 时文件输出附加
  reasoning 段落（此前仅控制台显示，文件模式静默丢失）。
- **format `--dry-run`**（E3）：复用真实分块/标题批次逻辑估算 chunk、请求数与
  成本，零网络调用；trans/batch 的 `--dry-run` 补充 `-n` 短别名（E7）。
- **trans `--temperature` / `--include-original`**（E4）：原配置项提升为 CLI
  旗标，可覆盖配置。
- **batch `--providers-pricing`**（E5）：与 trans/paper 一致的定价目录覆盖。
- **diagnose 成本估算**（E6）：按 provider/model 显示执行报告的预估成本。
- **format --resume 忽略位置参数时给出警告**（E8）。
- **paper 失败消息带 section 名并提示重试命令**（E9/E11）；paper dry-run 采用
  `OUTPUT_TOKEN_MULTIPLIERS` 输出倍率，full 作业按 full_model 计价。
- **paper --resume 索引错位检测**（E10）：输出存在但编号全不匹配时警告流水线
  或过滤条件已变更。
- **`config init --yes`**（L12）：非交互环境可覆盖已有模板，不再死于 Abort。

### 次要修复与清理

- 格式化标题 docstring 默认值更正（160/8，L7）；trans 会话计数去冗余（L8）。
- **appendix 输出文件名保留数字序号前缀**（L9）：与其它作业类型的文档顺序
  命名契约一致，排序与按索引 resume 不再被打乱。
- **trans 输入扩展名分级**（L10）：显式传入已知二进制文件（.png/.pdf/.zip 等）
  现在明确跳过并提示；未知类文本扩展名警告后保留（宽松契约不变）。
- 流式延迟计时改用 `time.perf_counter()`（L4），不受系统时钟跳变影响。
- 文档同步（L11）：README 命令表补 `format` 与 2.24/2.25 特性；paper 并发
  默认值三处漂移收敛；providers.yml 搜索顺序说明更正（2.23 起无 cwd）；
  pyproject 移除从未使用的依赖（litellm、prompt-toolkit、pydantic-settings）
  与过时 mypy override。

### Fixed

- **配置错误可见性**（M17）：YAML 根非映射时不再静默当空配置（改为警告）；
  未设置的 `${VAR}` 占位符从 DEBUG 提升为警告；空 providers 表给出明确错误
  而非裸 StopIteration；`config get` 区分"键不存在"与"值为 None"，且
  translation/format 等 unified 段的键现在可查询。
- **全局 default_model 从 default_provider 推导**（M18）：`default_provider:
  ollama` 的用户不再拿到字典序首个 provider（deepseek）的模型名。
- **format --resume 摘要检查覆盖当前参数**（M7）：此前 digest 由 checkpoint 自身
  存储的 model/prompt/预算重算，只能检出源文件变更——换了 `--model` 或 prompt
  后恢复会静默用新设置重试失败块。现在用当前运行的参数计算，不匹配即拒绝。
- **format 顺序路径单文件错误不再中止整个运行**（M9）：与并行路径一致，单文件
  异常计入失败并继续处理剩余文件。
- **标题截断改为取尾部**（M8）：模型在真实标题前输出注释/回显时，非上下文批次
  从头部截断会丢弃真实标题、保留噪声；现在与上下文批次一致取最后 N 个。
- **ask -o 与 chat -i 的 `~` 展开**（M12/L5）：`ask -i '~/x.md' -o out.md` 不再
  在 cwd 创建字面 `./~/` 目录；`chat -i '~/ctx.md'` 不再报文件不存在。
- **chat 首条回复失败回写模板化消息**（M14）：回退写入的用户消息与成功路径的
  种子消息一致（此前写入未模板化的原始上下文）。
- **chat 流式回复容忍纯字符串返回**（M15）：provider 返回 `str` 时不再逐字符
  打印。
- **`!!` 不再重复刚被拒绝的命令**（M16）：shell 命令仅在元字符校验通过后记录。
- **RuntimeError 错误前缀不再误导**（L6）：仅 API 来源的错误加 "API error:"
  前缀，服务层的恢复拒绝/写入失败等直接显示原始消息。
- **chunk span 不再漂移**（M2）：句子组分句先 strip 内容却按未 strip 长度记
  span；预算强制阶段又从内容长度累加重建所有位置——两者都让 FormatCheckpoint
  持久化的 span 偏离真实文本。现在未超限 chunk 透传原 span，hard-split 片段在
  父内容内精确定位（`locate_pieces` 从 chunk_balance 上移共享），不变量
  `original[start:end] == content` 对所有切分路径成立。
- **JSON payload 转义跟踪**（M4）：`\\"`（转义反斜杠+真闭引号）曾被误判为转义
  引号，导致后续转义修复全错；现在按前导反斜杠计数判断。字符串内的任意 C0
  控制字符（不再只有 \n\r\t）都会替换为 JSON 转义。
- **证书/代理配置错误不再无限重试**（M6）："connection failed: invalid SSL
  certificate" 曾因宽泛的 "connection" 瞬态关键词被反复重试；终态关键词
  （ssl/certificate/proxy 等）现在对重试判定具有优先权。
- **trans --dry-run 支持 notebook 与 glossary**（M10）：.ipynb 此前被静默跳过
  （报告 0 文件 0 token 直接 exit 0），glossary 也未参与估算——现在 dry-run
  走与付费运行相同的 notebook 分块管线（`plan_notebook_translation` 共享
  helper）并计入 glossary。
- **notebook 翻译尊重 glossary**（M11）：`--glossary` 此前对 .ipynb 静默失效。
- **trans --resume 导出不再误报冲突**（H1）：resume 运行合法覆盖上一次的部分
  导出——此前预检豁免了 resume，但导出时的存在性检查没有豁免，导致补完剩余
  chunk 后死于 "Output file already exists"。
- **batch 多 lane 运行 checkpoint 竞态**（H2）：`on_result` 会被多个 lane 工作
  线程并发调用，merge/计数/保存之间无锁，可能丢失结果甚至序列化崩溃；现已用
  锁将 merge + save 原子化。
- **checkpoint merge 幂等 + O(n) 查重**（M1）：`completed_task_ids` 改为 set，
  重复 merge 不再复制 result 条目（此前只去重 id、result 无条件 append）。
- **大任务 checkpoint 保存成本**（M3）：增量保存间隔随 checkpoint 大小增长
  （[10, 50] 有界），千 chunk 级翻译不再每 10 条全量重写大 JSON。
- **翻译导出与执行报告原子写**（M13）：text/markdown/JSON 导出与
  `--report` JSON 均改为 tmp+fsync+rename 原子写；报告写入自动创建父目录。
- **worker 异常不再丢弃已完成结果**（L1）：异常传播时已收集的部分结果挂在
  `exc.partial_results` 上，调用方可汇报已完成部分。
- **批处理排序逻辑单一来源**（M5）：删除 `batch_models` 中已漂移的死排序函数，
  抽出 `estimate_batch_task_tokens` 供排序与进度元数据共享（每任务仅 tokenize
  一次）。
- **ask 输入路径校验错误逃逸错误处理**（H3）：`validate_input_source` 移入
  `cli_errors` 块内，不存在的输入文件现在输出干净的 CLI 错误而非裸 traceback。

## 2.24.1 (2026-09-26)

### Changed

- **翻译 prompt（tech-paper-trans-compact）**：术语/专有名词标注从"首次出现"
  改为"所有出现"；新增长难句拆分风格要求（从句单独成句或入括号，主干句保持
  清晰直接），附直译 vs 调整后示例。
- **翻译默认参数调大**：`max_chunk_tokens` 6000 → 10000，
  `max_output_tokens` 8192 → 20000，减少长 chunk 截断风险。

## 2.24.0 (2026-09-22)

深度审查第二批 + 第三批 + 第四批 + 第五批：数据丢失与已付费工作保护（输出冲突
预检、部分失败改判、checkpoint contract 补齐），重试/限流/并发正确性，解析/
成本/导出正确性，性能优化与三项增强。716 测试全绿。

### 行为变更（脚本/CI 需关注）

- **部分 chunk 失败的文件不再算成功**：trans 中任一 chunk 失败，该文件计为
  partial（仍导出，失败 chunk 按原文），session 汇总计入 failed_files → 退出码
  非零。依赖"部分失败也 exit 0"的脚本需调整。
- **format --resume 仍有失败 chunk 时退出码非零**（与 format 常规运行的失败
  语义对齐）；checkpoint 拒绝时也非零。
- **batch 导出 split 模式保留全部模型的答案**：同组多模型结果导出为
  `<name>.md` / `<name>_1.md` / …，不再静默丢弃付费输出。
- **非 resume 重跑不再直接覆盖 checkpoint**：旧 checkpoint 先改名 `.bak`。
- **quota/欠费类错误改为终局（不再重试）**：`quota exceeded` /
  `insufficient_quota` 等计费类失败直接终局（新增 BILLING 类别），回退到
  fallback provider 仍然生效——同一 key 反复重试只会继续烧钱。
- **限流等待超时不再吃重试预算**：acquire 超时的任务标记 throttled 并队尾重排
  （预算不动），重试预算耗尽后按普通失败走 fallback 链，不再占用 worker
  阻塞 ~4 分钟。
- **batch 并发改为按 (provider, model) 分池**：每个 lane 按自己的 burst 限额
  定并发，不再全 batch 被最紧的 provider 掐到它的下限。
- **batch 导出尊重 --force**：输出目标已存在且未加 `--force` 时导出报错
  （FileExistsError），不再静默覆盖；后缀无法识别格式时直接报错而不是把
  JSON 写进 `.txt`。
- **chat `!命令` 遇 shell 元字符明确拒绝**：`|;&<>()$\`` 不再被静默拆成
  argv 字面量或升级 shell=True；引号包裹的参数照常执行。

### Added

- **trans/batch `--dry-run`**（5.2）：复用真实切分管线与定价目录，零网络调用
  输出 chunk/请求数、输入/输出 token 估算与预估成本。
- **`config set/get`**（5.3）：`config set providers.deepseek.api_key sk-...`、
  `config set translation.max_chunk_tokens 3000`；行级编辑保留文件内注释与
  其他 provider；键不存在时回退原子 dump（providers.yml 保持 0600）；
  `config get` 对密钥类键只显示"已配置"不回显明文。
- **chat 会话增强**（5.4）：`/save` 持久化完整会话（含 provider/model/
  temperature），新增 `/resume` 恢复；历史按 token 预算（6000）自动截断最旧
  轮次（system prompt 永不淘汰，至少保留一轮）；`/search` 输入按字面量转义
  （`/search (as of` 不再 re.error 裸崩）；初始上下文回复失败时保留 seeded
  context 进历史。
- `trans` 多文件 + 单文件样式 `-o` 的冲突在花费前被拒绝（OutputTargetError）；
  已存在的输出目标在无 `--force` 时同样在任何 API 调用前拒绝（resume 豁免）。
- `format` 的多文件单文件输出守卫提取为共享 `path_resolver.validate_multi_input_output`。
- FormatCheckpoint 升级 v4：携带 `config_digest`（源文件内容 + prompt + model +
  chunk 预算 + format type 的 sha256），resume 拒绝 v≤3 与摘要不匹配的
  checkpoint（改过源文件后 `--resume` 不再把旧结果错拼到新内容）；失败的标题
  批次同时记录 `context_headings`，resume 还原层级参考上下文（与全新运行
  完全对称）。
- `--inplace` 部分成功的 resume 先写 `源文件.bak` 再覆盖。
- CI 测试 job 加覆盖率门禁（`--cov-fail-under=76`，只升不降）。
- `ProviderAdapterCache` 生命周期：LRU key 用 API key 的 sha256（明文 key 不再
  常驻内存元组）、generation 计数（`clear()` 后凭证轮换立即生效）、LRU 淘汰
  与 `close()`/atexit 关闭底层 HTTP client（此前最多泄漏 128 个连接）。

### Fixed

- token 计数缓存按字节总量上限（64MB）淘汰（5.1）：条目是整篇文档，原固定
  1024 条的 LRU 可能常驻数百 MB。硬切分二分搜索保持与旧实现逐字节一致
  （前缀 token 计数非单调，窗口搜索会改变切点——已用 parity 测试锁定）。
- batch `_validate_models` 连接探测并行化（5.6）：一个死端点不再把整个校验
  阶段拖满超时；结果与输入顺序保持一致。新增 `--skip-validation` 旗标可
  跳过连接测试直接运行。
- `binary_splitter` 段落切分 find-miss → RecursionError（$$ 合成段落在自定义
  分隔符下无法在原文中定位，同输入无限递归）：回退字符偏移切分（优先吸附空白
  边界）+ 深度上限强制切分兜底，"切分拼接 == 原文"不变式保持。
- paper_explain CRLF 文件的受保护区偏移漂移：`splitlines()` 丢 `\r\n` 但按
  长度 1 计数，每行偏 1 字节使围栏检测错位；入口统一换行符后解析、偏移与
  实际发送文本一致。
- chunk_balance 合并保留双侧 metadata（原来 `{**a, **b}` 静默丢左侧 heading
  等上下文）；输出 span 改为对源定位重算（splitter 会 strip、merge 会插
  分隔符，原累计偏移全是漂移的假坐标）。
- 成本估算区分 cache-hit 价：`format_cost_estimate` 接受
  `input_cache_hit_tokens` 并显示命中价（DeepSeek 命中价约为输入价 1/10，
  全按输入价计会大幅高估）。
- tiktoken 缺失的 word-count 回退加 CJK 字符下限（无空格中文原来整段算 1 个
  "word"，切分会严重超预算直到 provider 拒绝）。
- DeepSeek 8192 子串钳制仅在 providers.yml 未声明 maximum 时生效（代理镜像
  等自定义模型名不再被错误钳制）；已知精确模型 id 的硬上限仍然生效。
- CSV 导出取消 100 字符截断（不再静默丢弃付费输出），单元格 `=,+,-,@` 前缀
  `'` 防电子表格公式注入；markdown 导出中 LLM 输出加自适应长度 fence（内嵌
  代码块不再破坏结构）。
- fallback 链排除主端点本身并按 (provider, model) 去重（保留首次出现），
  不再把刚失败的端点当 fallback 重试。
- `md_path_discovery` glob 支持 `**` 递归；`--config` 支持 `~` 展开
  （与 diagnose/paper 对齐）。
- ask 的输出覆盖检查提前到 API 调用之前（原来在付费之后才检查）。
- `trans` 输入解析支持 `~` 展开（引号包裹的 `'~/docs/*.md'` 不再 File not
  found），目录展开统一为绝对路径。
- batch `_validate_models` 不再污染共享 ConfigManager（原来返回后停在最后一个
  校验模型上并残留采样 override 与 model override）。
- token/成本汇总统一为"所有 attempts"口径（与 ExecutionReport 一致）：trans 的
  控制台汇总、session 总量（含 partial 文件的实际花费）、notebook 的统计都不再
  漏算失败尝试烧掉的 token。
- `atomic_write_text` 加固：唯一 tmp 名（pid+随机后缀，双进程并发保存不再共用
  同一 tmp）+ replace 前 fsync + 可选 chmod（秘密文件 0600）+ 失败清理 tmp。
- 退避加 full jitter（`uniform(0, delay)`）：几十个任务同一瞬间失败时不再在同一
  瞬间集体重试，重新同步压力到刚喘过气的 provider。
- 空错误消息默认按瞬态重试（多个 SDK 连接错误 `str(e)` 为空，原来直接终局）；
  数字状态码改词边界匹配（"500" 不再劫持 "context length is 15000"）；
  `RetryPolicy` 真正接入 BoundedRetryRunner。
- Ctrl-C 不再静默丢弃排队重试：中断时 pending/retry-heap 的任务产出显式
  Interrupted 结果进报告与 checkpoint（resume 接手），指标新增 `abandoned`，
  successful+failed+abandoned 恒等于 total。
- 限流器卫生：配置变更就地更新 bucket（保留已积累 token，不再白送满 burst）、
  浮点比较加容差、wait-warn 去重表移到实例字段并在锁内更新。

## 2.23.0 (2026-09-22)

全面审计修复：3 Critical + 10 High + 约 20 Medium，测试链路补真实执行链覆盖，
工程卫生（打包/钩子/版本单一源）。589 测试全绿，mypy 清零并开始真正把关。

### 行为变更（脚本/CI 需关注）

- **cwd 下的 providers.yml 不再并入运行时 provider 配置（安全修复）**：此前在任何
  含 providers.yml 的目录运行 ask-llm，该文件的 base_url 会接管请求并把解析出的
  API key 发过去（凭证劫持）。运行时配置现在只读 `ASK_LLM_PROVIDERS_YML` →
  `~/.config/ask_llm/providers.yml` → 包内副本；cwd/repo 根副本仅供 pricing 与
  模型限额等目录数据读取。
- **ask 的路径型缺失输入直接报错**：`ask-llm -i typo.md` 此前把 "typo.md" 当字面
  prompt 发送并计费；现在路径样式的缺失输入在调用前报 FileNotFoundError。
  纯文本输入不受影响。
- **format / batch / config test 失败现在返回非零退出码**：此前 format 无论成败恒
  exit 0，config test 对连接失败/未知 provider 也 exit 0。依赖"恒成功"的脚本需调整
  （与 trans/paper 对齐）。
- **旧 checkpoint 在 resume 时被拒绝**：`config_digest` 从"文件路径字符串"改为
  "输入内容 + 任务负载的 sha256"，且 resume 时校验不一致即拒绝（提示删除重跑）。
  2.22 及更早的 checkpoint 全部失效——宁可重跑，不可错拼。
- **pre-commit ruff 钩子升级到 v0.8.4 且覆盖 tests/**：此前 v0.1.9 读不到
  `[tool.ruff.lint]` 规则集（只跑默认规则），tests/ 从不被 lint。mypy 钩子摘掉
  `|| true`，32 个存量类型错误已修复，mypy 现在真正把关提交。

### Fixed（Critical）

- **句子切分丢尾句（数据丢失）**：`binary_splitter` 的句对循环
  `range(0, len-1, 2)` 丢掉 `re.split` 带捕获组返回的尾段元素——任何走句子切分路径的
  超预算段落都会静默丢失最后一句。补"切分拼接（空白归一化）== 原文"不变式测试。
- **pip 安装后默认提示词必炸**：`@prompts/...` 只按 cwd 向上找项目根。现项目根优先、
  包内 `ask_llm/prompts/` 兜底（与 paper 管线先例一致），用户自定义永不被遮蔽。
- **pip 安装后 providers.yml 全部静默失效**：包内 `config/providers.yml` 不在搜索
  路径、repo 根启发式在 site-packages 下失效（provider 回退 + 成本估算双双失效且
  开发环境无法复现）。现打包副本入搜索路径末端，repo 根启发式加 pyproject 哨兵。

### Added

- **GitHub Actions CI**：push/PR 自动运行 ruff check/format、mypy、pytest
  （Python 3.10 与 3.12）与 bandit 安全扫描；新增 dependabot（pip + actions 每周）。
  `scripts/check_code_quality.sh` 的 mypy/bandit 由非致命告警改为致命错误；
  dev extras 补 `pytest-benchmark`。

### Fixed（High）

- **交互式保存 API key 不再写坏配置**：保存目标固定为
  `~/.config/ask_llm/providers.yml`（此前优先写 cwd 的 providers.yml），不存在时
  从目录副本字节级播种（保留注释与结构）；写入走唯一 tmp 名 + fsync + `os.replace`
  原子路径并 chmod 0600。
- **chat `!shell` 不再泄漏注入的 API key**：key 会经 `apply_interactive_key` 进入
  `os.environ`（llm-engine `${VAR}` 解析所需），现在 shell 子进程收到剔除了当前
  provider key 的 env 副本。
- **providers.yml 按 (路径, mtime, size) 记忆化解析**：一条命令此前读盘+YAML 解析
  2-3 次（运行时合并 / pricing / 模型限额各一次），现在每进程一次，`${VAR}` 解析
  仍按调用实时进行。
- **ConfigManager overrides 全局单槽跨 provider 串 key**：交互式 gate 粘贴的
  api_key 与采样参数会泄漏到 batch/fallback 的其他 provider；`_model_override`
  伪 key 混入 model_validate 输入。现 overrides 按 provider 隔离，model 覆盖独立
  字段，对外 API 不变。
- **paper 一败全弃**：单个 job 重试耗尽会丢弃全部已付费成功结果（不落盘）。现成功
  job 照常写盘 + 失败计数入结果，CLI 打印部分成功提示。
- **heading 格式化多一行即整文件报废**：LLM 夹带多余标题行触发 apply 数量校验
  raise，此前所有 batch 花费作废。现按序截断到期望数（上下文批次仍取尾部窗口）。
- **重试堆 TypeError 炸整批**：堆元组 `(due, task, retry)` 在 due 时间戳相同
  （粗粒度时钟/同拍失败）时比较 task 对象——pydantic/数据类不支持 `<`。现插入单调
  序列号；回归测试在旧代码上精确复现 TypeError。
- **body 格式化 resume 丢 frontmatter**：checkpoint 现携带 carve 出的 frontmatter
  （v3），resume 重新附着；v2 旧文件从源文件重提取兜底。
- **`--inplace` 非原子写可损坏源文档**：`FileHandler.write`/`write_chunked` 与
  batch JSON 导出统一走 tmp + `os.replace` 原子写，中断不再截断目标文件。

### Fixed（Medium 精选）

- token 计数：encoding 子串匹配改最长 key 优先（gpt-4o 曾命中 gpt-4 的 cl100k，
  CJK 偏差 10-20%）；kimi/glm/minimax 纳入近似安全余量；tiktoken 缺失的空格分词
  兜底从 DEBUG 升为一次性 WARNING。
- 限流：siliconflow/aliyun/kimi-code 补真实默认值（原落 60rpm 兜底）；被限流
  WARNING 每 key 每分钟至多一条。
- 错误分类：瞬时服务端签名（500/502/503/overloaded/…）优先于宽泛校验词——
  "502: invalid upstream response" 不再被判成终态；宽泛词（invalid/required/
  missing）退居表尾兜底。
- auth 错误去重改按 provider/model 维度：一个 provider 的 401 不再静音其他
  provider 的鉴权报错。
- 响应解析：`unwrap_translation_payload` 仅当响应以 JSON 对象开头（可带围栏）才
  尝试解包——译文中合法出现的 JSON 示例不再被破坏性改写。
- CLI 一致性：ask/chat `--prompt` 的 `@`/`~` 路径显式解析、缺失即报错（不再静默当
  字面文本）；paper `--dry-run` 不再强制过 API-key gate；format `--type` 校验提前到
  任何配置加载之前；`ask` 激活 `general.stream_default` 配置；交互式 key 注入收敛
  为单一入口（含 adapter 缓存失效——interactive_config 路径此前缺失）。
- 加固：非 resume 重跑覆写已有 checkpoint 前先警告；trans 输出存在性检查提前到
  跑之前（原在全部 token 花完后）；串行翻译路径获得与并行路径一致的 per-file 容错；
  paper `_split_by_h2` 尊重代码围栏（围栏内 `##` 不再切分 section）；batch 排序与
  进度元数据共享一次 tokenize（原整批展开+编码两遍）。

### Changed（工程卫生）

- 删除过期文件：`build/`（幽灵模块会被打进 wheel）、`setup.py`（2.15.1/py3.8
  旧元数据）、`demo.py`（2.15 API 遗物）、`requirements.txt`（与 pyproject 双维护）。
- 版本单一源：pyproject `dynamic = ["version"]` 读 `ask_llm.__version__`。
- `providers.yml` 打包副本改为指向仓库根的 symlink（沿 prompts 先例），终结双拷贝
  漂移。
- `.gitignore` 重整：去掉 `**/.**`（隐式吞掉一切点目录、也掩盖了本地数据）与全局
  `*.txt`、`test/` 地雷，改为本地目录显式清单。
- 测试：真实执行链端到端测试（假 in-process adapter 驱动真 runner + checkpoint
  生命周期：SIGINT → 落盘 → digest 校验 resume）；config/env、engine_facade、
  merge、format_markdown_file、chunked_llm_job 等零覆盖模块直测；conftest 增加
  全局状态 autouse 复位。

### Backlog（后续建议，本次未实施）

- 架构项：不可变 `EffectiveConfig` 值对象（替代四处进程级可变全局协同）；统一并发
  调度拓扑（trans 多文件嵌套线程池 × 全局令牌桶）；错误分类在 raise 点携带
  `ErrorCategory`（关键词表退化兜底）；`exit_for(result)` 全量退出码协议。
- 深修项：splitter strip 后 span 漂移的位置感知拼接深修；env 覆盖层按声明类型解析
  （`_parse_env_value` 子串猜测已在本次局部收窄）；`--providers-pricing` 补 batch；
  跨命令 CLI 短选项统一（`-p`/`-a` 等）。

## 2.22.0 (2026-08-18)

第三轮重构：行为缺陷修复 + CLI 错误处理统一 + gate 分层净化 + 死代码清扫（净 −700 行）
+ 重复逻辑收敛（~12 处）+ 配置健壮性（公开导入路径与配置 schema 变更，故升 minor）。

### Fixed（真实 bug）

- **`ask --metadata` 对文件输出失效**：`process_to_file(include_metadata=...)` 参数从未被
  使用，`AskResult.output_content` 无条件拼接元数据 → 文件输出恒带元数据。现按旗标拼接
  （含回归测试）。
- **`trans` 退出码语义缺失**：丢弃 `TranslationSessionResult`，全部文件失败仍 exit 0。
  现失败文件数 > 0 → 打印摘要 + exit 1（与 paper 一致；报告仍照常导出）。
- **batch 跳过 provider 警告打印两遍**（服务内 + CLI `print_skipped_providers`）；保留
  CLI 侧一份。
- **text 翻译 chunk 失败警告打印两遍**（`translate_and_export` + `export_text_file` 各
  一遍）；保留导出侧一份。
- **paper 并发数展示与实参不一致**：日志打印夹紧值、实际传未夹紧的
  `options.concurrency`；统一为同一值。
- **translation 双报告不一致**：会话报告与 `--report` 导出报告对同一批结果构造不同的
  metadata；统一为单一 `_build_report` 构造点（导出复用会话报告）。
- **`engine_facade` 静默吞异常**：providers 目录加载失败零日志即返回 `{}`；补
  `logger.warning`。
- **paper 命令缺 Ctrl-C 处理**（其余命令均有）；随错误级联统一补齐。

### Changed（统一与分层）

- **CLI 错误处理统一**：`cli_errors` 增加 `KeyboardInterrupt` 分支（提示 + exit 1），
  全部 8 个命令接入；删除 batch/trans/paper/format_cmd/diagnose 五份逐字重复的手写
  except 级联（ask 此前裸 re-raise 走 click 的 "Aborted!"，chat 的 REPL 内层
  "Goodbye!"/exit 0 保留）。
- **`utils/api_key_gate` 纯净化**：删除 `require_resolved_api_key`（与纯版
  `ensure_resolved_provider_keys` 逻辑等价）；交互式 gate 移入
  `config/cli_session._interactive_api_key_gate` 并入 `gate_api_key_or_exit`。utils 层
  不再 import typer（新增 AST 回归测试）。**行为变化：batch 缺 key 不再交互式补 key，
  而是 fail-fast 报错**（`--skip-api-key-check` 语义不变）。
- **paper 新增 `--retries`**（与 trans 对齐），经 `PaperExplainOptions.retries` 回退
  `paper.retries` 配置。
- **`{content}` 合并规则三份 → 一份**：`utils/prompt_resolver.expand_prompt` 为唯一实现
  （processor / batch_models 排序 / batch_processor 进度元数据三处调用）。
- **`_load_prompt_from_file` 三份 → 零份**：均为 `prompt_resolver.load_prompt_template`
  纯转发，删除后调用点直连（含 md_heading 逐行相同的冗余覆写）。
- **format 双执行入口合一**：`run_sequential_format`/`run_parallel_format` →
  `run_format(max_workers)`（≤1 走串行）；CLI 两处 13-kwarg 调用点合并为一处。
- **翻译失败 `TranslationJobResult` 构造 ×7** → `translation_options.failed_job_result`
  工厂。
- **输出路径解析统一**：text/notebook 两份 →
  `path_resolver.resolve_translation_output_path`；`_is_directory_output`/
  `_resolve_trans_input_paths` 转正为公开名（`cli/common` 的私有名再导出与
  `cli/__init__` 导出删除，测试改从 `utils.path_resolver` 导入）。
- **`ModelConfig`+fallback 三步组合 ×3**（text/notebook/paper）→
  `fallback_chain.model_config_with_fallback`。
- **processor 三处 provider.call kwargs 构造** → `_call_kwargs` + 流式单值/迭代分流
  `_iter_provider_response`。
- **task_executor 双分支**（paper/translation ~100 行平行段）共享
  `_attempt_context`/`_verbose_api_params`/`_success_metadata`；`_auth_error_logged`
  转正公开 `auth_error_logged`（消除最后的跨类私有探取）。
- **md_heading 两个同构 worker 合一**（resume 复用同一单元元组）；`_process_batch`
  未用参数删除。**md_body**：resume 失败块线性扫描 O(n²) → dict；`chunk_spans` 字典
  构建两次 → 一次。
- **配置健壮性**：loader 在 `UnifiedConfig.model_validate` 前校验顶层未知节（笔误
  fail-fast，嵌套节不动以兼容 providers 合并形状）；`config/context` 运行时叶子化
  （typing-only 导入 loader + 清空 `config/__init__` 贪婪再导出），打断
  `loader → engine_facade → core → utils → config.context` 包级环——实测
  `import ask_llm.config.context` 的模块加载从 60+ 降到 26。

### Removed（死代码清扫，A9 收尾）

- **完全死代码**：`context.get_config()`（全部走 `get_config_or_none`）、
  `model_limits.get_model_limits`、`rate_limiter.set_limit`、
  `binary_splitter.DISPLAY_MATH_PATTERN` ×2、`chat._shell_history`、
  `ProcessingResult.output_path`、`_BatchResult.meta`（heading 版）、
  `RunMetrics.average_latency`、`provider_cache` dict 兼容分支 + `info()`、
  `batch_checkpoint.load` 冗余覆写、`batch_processor` hasattr 恒真分支等。
- **仅测试引用**（代码与测试同步删除/改指向）：`RetryPolicy.should_retry`/`as_callable`、
  `LogContext.with_attempt`/`with_provider_model`、`TokenCounter.format_stats`/
  `truncate_to_tokens`、`FileHandler.is_text_file`、`BaseCheckpoint.add_failed_task`、
  `Translator.generate_prompt`（测试改经 `prompt_template_for_batch` 展开）、
  `MarkdownTokenSplitter._find_code_fence_ranges` 包装（测试直指 `MarkdownStructure`）、
  `cli/common._offset_task_ids`、`TranslationService._TextTranslationJob` 别名与两个
  兼容委托方法。
- **死配置管道（schema 变更）**：`translation.min_chunk_merge_tokens`（2.19 起声明
  ignored，5 层管道全拆，含 `rebalance` 的 `min_merge_tokens` 形参）；`text_splitter`
  配置节（零读取，类+字段+模板+夹具全删；旧配置含该节会得到 deprecation 警告而非报错）。
- 卫生：删除 `core/tasks/` 残留 `__pycache__`；修复 AGENTS.md Service Layer 示例漂移
  （仍引用已删除的 `resolve_provider_and_model_or_exit`）；pre-commit 通用密钥正则改
  单行匹配（原 `\s*` 跨行把 YAML 节头 `token:` 误判为密钥）。

### Tests

- 461 passed / 1 skipped（2.21.0 为 468；新增 7 项行为/分层回归，移除 14 项仅测死代码
  的用例）。

### Version

- 2.21.0 → **2.22.0**

## 2.21.0 (2026-08-18)

评审遗留第二轮：ask/chat 真实 bug 修复 + 命令层服务下沉 + provider/model 解析收敛单一入口
+ paper 功能瘦身（净 −261 行，删 `core/tasks/` 包；公开导入路径变更，故升 minor）。

### Fixed（真实 bug）

- **`chat` 初始上下文模板用 `str.format` 渲染**：模板或正文含字面 `{`/`}`（LaTeX/JSON）时直接
  崩溃，违反 `RequestProcessor` 明文规定的 replace 语义。下沉后统一走
  `create_chat_history`（replace 语义），含花括号回归测试。
- **`chat` 初始轮裸调 `llm_provider.call`**：绕过 `RequestProcessor`，无 `ReasoningChunk`
  处理、无失败回滚。改与 `_send_message` 共用 `_stream_assistant_reply`。
- **`chat` 会话 model 二次重默认**：用原始 CLI `--model` 而非已解析 `final_model`。
- **`ask` 流式路径 model 注入不一致**：流式传原始 `model`（可能 None），非流式经服务注入
  已解析 model；两路统一走 `AskService.iter_stream`（注入 `self.model`）。
- **`ask --include-reasoning` 流式丢弃正文**：`ReasoningChunk.content` 被丢弃，答案文本
  从不显示（batch 收集器同时累积 content+reasoning，此处语义应当一致）。现 content 实时
  流式输出、reasoning 之后以暗色块输出。
- **`ConfigManager` 不校验 `default_provider`**：坏 YAML 默认值迟滞到首次
  `get_provider_config` 才报错。现构造时回退第一个 provider + warning。

### Changed（收敛与瘦身）

- **`cli_session` 单一解析入口**：`resolve_and_prepare`（resolve → set_provider →
  apply_overrides）+ `gate_api_key_or_exit`；删除
  `apply_cli_overrides_and_gate_api_key`、`resolve_provider_and_model_or_exit` 与死代码
  `resolve_default_model_or_exit`。五个命令统一走同一对入口；trans/paper 不再双重
  `set_provider`；`format_cmd` 私有 model 解析与中文独立报错路径删除。ask 保持 dry-run
  之后才 gate（dry-run 无需 API key）。
- **`RequestProcessor._format_prompt` 转正为 `format_prompt`**（此前被 cli 与
  task_executor 跨模块私有访问）；`iter_process_raw_stream` 参数 `prompt_template` 更名
  `prompt`（实参为完整 prompt）。
- **`AskService.iter_stream`**：新增流式入口，拥有 prompt 格式化与 model 注入；CLI 仅剩
  展示循环。**`ChatSession.from_initial_context`**：新增引导类方法（历史组装 + 初始回复），
  chat 命令缩为「解析 → 建 provider → start」，消灭 4 处函数内 deferred import。
- **字面量收敛**：`gpt-3.5-turbo` → `constants.DEFAULT_BATCH_FALLBACK_MODEL`；
  `DEFAULT_FALLBACK_MODEL` 删除（`PaperConfig.full_model` 默认值为唯一来源）；
  `"ollama"` 免 key 特判 → `api_key_gate.PROVIDERS_WITHOUT_API_KEYS`（三处共用）；
  删除 kimi-code 环境变量死分支（通用公式已产出 `KIMI_CODE_API_KEY`）。
- **paper 瘦身**（无新抽象，全部为合并/删除）：
  - 路径解析三重复 → 复用 `utils/prompt_resolver.resolve_prompt_file`；
  - legacy `pipeline=None` 分支删除（入口 `_pipeline_or_builtin()` 归一，等价性有既有
    测试背书）；死符号 `SECTION_ORDER` / `split_markdown_by_headings` /
    `paper_prompt_dir_docs_relpath` 删除；
  - 两份 H2 切分器合并为 `_split_by_h2(keep_leading=...)`；slug 函数合一；
  - 5 处 job-key 查找收敛为 `_entry_for_stem`（公开方法名保留）；
  - `PaperSessionResult` 缩为 `{status, error}`（其余字段均 write-only）；prompt 组装
    四重奏合并为 `_render_job_prompt`；
  - `core/tasks/` 包删除（仅为一个 27 行工厂存在）；`BatchTask.paper_mode` legacy 字段 +
    validator 一并移除。

### Tests

- 新增：`iter_stream` ×4、`ChatSession.from_initial_context` ×6（含花括号回归、
  ReasoningChunk、失败回滚）、`resolve_and_prepare` 未知 provider 退出、
  ConfigManager 非法默认回退。移除 2 个 legacy-only 测试。
- 全量：468 passed, 1 skipped。`ruff check` / `ruff format --check` 全过。

### Version

- `pyproject.toml`、`src/ask_llm/__init__.py`、`README.md` 升至 2.21.0。

## 2.20.0 (2026-08-18)

评审 V2 A9（清死代码/shim）+ 三处真实 bug 修复。删除 `core/batch.py` 兼容 shim
（公开导入路径变更，故升 minor）。

### Fixed（真实 bug）

- **`typer.Exit` 被 `except RuntimeError` 吞掉**（`format_cmd.py` / `trans.py` / `batch.py`）：
  `typer.Exit` 是 `RuntimeError` 子类，`format --resume` 成功路径的 `Exit(0)` 会被误标为
  「API 错误」并以 exit 1 退出。三处均在 `except RuntimeError` 前补 `except typer.Exit: raise`
  （与 `paper.py`、`cli/errors.py` 的既有模式对齐）。新增回归测试
  `tests/unit/test_cli_exit_codes.py`。
- **`md_body_formatter.py` 引用未导入的 `get_config`**：body 格式化每个 chunk 调用必触发
  `NameError`。改为 `__init__`（主线程）捕获 `max_output_tokens` 为实例属性，同时消除
  worker 线程读取全局配置的隐患。
- **`format_cmd` bootstrap 绕过 API key gate**：内联重写了 config 加载且未做 key 预检。
  改用 `load_cli_session` + `apply_cli_overrides_and_gate_api_key` 统一入口（与 ask/trans 一致）。

### Changed（A9 死代码清理与收敛）

- **删除 `core/batch.py` re-export shim**：26 处导入迁移至 `batch_models` / `batch_processor`。
- **`markdown_token_splitter.py` 删死委托**：`_tok` / `_fits` / `_pos_in_code_fence` 与 3 个
  pattern 别名移除；`md_body_formatter` 改直连 `TokenCounter.count_tokens`。
- **`checkpoint.py` 提取 `atomic_write_text()`**：`format_checkpoint.save` 复用，从非原子
  `write_text` 改为 tmp + `os.replace`。
- **统计收敛单一来源**：删 `batch_processor` 两层 thin delegate（`calculate_statistics` /
  `calculate_statistics_by_model`）；`paper_service` / `batch_service` 直连
  `BatchStatistics.from_results`；`_export_single` 20 行手工求和替换为新增 classmethod
  `BatchStatistics.combined_from_results`。
- **providers.yml 收敛单一解析入口**：新增 `config/providers_catalog.load_first_providers_yml()`，
  `utils/pricing.py` 与 `utils/model_limits.py` 各删约 30 行重复的路径候选 + YAML 解析 +
  错误处理；显式路径优先级提升为最高。

### Tests

- 新增：`tests/unit/test_cli_exit_codes.py`（resume 成功 exit 0、错误类型消息不被误标、
  key gate 经统一入口调用）。
- 全量：458 passed, 1 skipped。`ruff check src/ tests/` 全过。

### Version

- `pyproject.toml`、`src/ask_llm/__init__.py`、`README.md` 升至 2.20.0。

## 2.19.3 (2026-07-19)

D6 — 增量 checkpoint（评审 V2 §8 R1 item 3）。`batch`/`trans` 运行期间周期性落盘，
硬杀（SIGKILL/OOM）最多丢失 ~10 条结果而非整批。

### Fixed（数据完整性）

- **D6 — `run_with_checkpoint` 运行期间增量 merge + 周期 save**（每 10 条成功结果落盘一次）。
  此前 checkpoint 仅在运行结束后保存（B5 已覆盖优雅 Ctrl-C），硬杀则丢失自上次 checkpoint 以来的全部
  进度。`BoundedRetryRunner` 新增 `on_result` 回调（主线程，每条结果追加后触发），`run_with_checkpoint`
  用它增量 merge 成功结果并节流保存；`merge` 非幂等，故终态不再 bulk re-merge，仅 save 一次。

### Changed

- `core/concurrent.py`：`BoundedRetryRunner.run_with_metrics` / `run` / `run_bounded_with_retries`
  新增 `on_result` 回调（默认 None，回调异常仅告警不中断）。
- `core/batch_processor.py`：`process_global_tasks(on_result=...)` 透传。
- `core/global_batch_runner.py`：`run_global_batch_tasks(on_result=...)` 透传。
- `core/command_runner.py`：`run_with_checkpoint` 构造增量回调，去掉终态 bulk merge。

### Tests

- 新增：`test_on_result_fires_per_result_in_order`、`test_on_result_exception_does_not_break_run`。
- 全量：456 passed, 1 skipped。ruff clean。改动文件 mypy 无新增错误（`batch_processor.py:295` 的
  `release(slot_idx)` 报错为 NullProgressPresenter 联合类型既有 narrowing 缺口，非本次引入）。

### Version

- `pyproject.toml`、`src/ask_llm/__init__.py`、`README.md` 升至 2.19.3。

## 2.19.2 (2026-07-19)

D5 — resume 无损重组（评审 V2 §8 R0 顺延项）。`ask-llm format --resume` 现在与全新跑产出结构一致，
不再强制 `\n\n` 重排。

### Fixed（数据正确性）

- **D5 — `BodyFormatter.resume_from_checkpoint` 改用 position-aware 重组**（消费 `start_pos`/`end_pos`
  与原始块间空白），与全新跑一致。此前 resume 走 legacy `_join_chunks`（强制 `\n\n`），同一输入断点
  续跑与全新跑产出结构不同（连续列表项/紧凑表格被插入空行）。

### Changed

- `core/format_checkpoint.py`：`FormatCheckpoint` 新增 `original_text` + `chunk_spans`；
  `CHECKPOINT_VERSION` 1 → 2。`from_dict` 容忍 v1（无 spans → 回退 legacy join）。
- `core/chunked_llm_job.py`：`_save_checkpoint` 新增可选 `original_text` / `chunk_spans`。
- `core/md_body_formatter.py`：`format_body` 保存时写入 body 原文与每块 span；`resume_from_checkpoint`
  优先 position-aware join，缺失时回退 legacy。

### Tests

- 新增：`test_resume_uses_position_aware_join`（v2 checkpoint → 单换行保留，无强制空行）。
- 全量：457 passed, 1 skipped。ruff / mypy（改动文件）clean。

### Version

- `pyproject.toml`、`src/ask_llm/__init__.py`、`README.md` 升至 2.19.2。

## 2.19.1 (2026-07-19)

R0 — 数据正确性止血（评审 V2 §8 R0）。把 V1 修了一半的 B2/B4 在"切分-预算-重组"主干上彻底收口：
安全系数、prompt 开销、frontmatter/栅栏保护现在收敛到唯一所有者（`TokenBudget` + `BinarySplitter`）。
**D5（resume 无损重组）顺延至 R1**（需要 checkpoint schema 变更）。

### Fixed（数据正确性）

- **D1 — `TokenBudget.fits()` 对近似模型（DeepSeek/Qwen）施加 `APPROX_TOKEN_SAFETY_FACTOR`**。
  此前只有 hard-split 路径削减预算，快路径"整块放得下"按原始 cl100k 计数放行，中文块真实 token 数溢出
  provider 上下文窗口。安全系数现在是单点所有者（`content_max_tokens`），`fits()` 与 `hard_split()` 一致、
  不重复施加。
- **D2 — `prompt_overhead` 从 prompt 模板实测并预留**，覆盖所有切分点（`BodyFormatter.format_body`、
  `TextFileTranslator.prepare`、`NotebookTranslator.translate_notebook`、`chunk_balance`）。每块预算现在覆盖
  prompt + content，关闭 content-only 溢出（评审 §4.4.4）。`chunk_balance` 的
  `plain_text_chunks_by_tokens` / `rebalance_translation_chunks` / `_split_by_token_budget` /
  `_merge_adjacent_greedy` 新增 `prompt_overhead` 参数。
- **D3 — 正文格式化前剥离 YAML frontmatter，结束后原样回贴**。正文 LLM 不再改写文档元数据
  （title/date/tags）。position-aware 重组在剥离 frontmatter 的正文上运算，chunk span 保持正确。
- **D4 — 翻译 rebalance 不再从栅栏中间切断代码块**。`chunk_balance._split_by_token_budget` 改为委托
  `BinarySplitter`（栅栏感知），删除 ~40 行重复切分实现；merge 步骤改走 `TokenBudget.fits`，合并块同样
  遵守安全系数 + 开销。

### Changed

- `core/binary_splitter.py`：`TokenBudget` 新增 `_raw_content_cap`；`content_max_tokens` 对近似模型施加安全
  系数；`hard_split` 传原始 cap（系数在 `split_hard_by_max_tokens` 内部只施加一次）。
- `utils/chunk_balance.py`：`_split_by_token_budget` 主体替换为 `BinarySplitter` 委托；栅栏保护 + 安全系数 +
  开销由唯一 splitter 继承。
- `core/md_body_formatter.py`：`format_body` 剥离 frontmatter、实测模板开销、对正文重组、回贴 frontmatter。
- `services/text_file_translator.py`、`utils/notebook_translator.py`：先构造 translator、实测
  `prompt_template_for_batch()` token、把 `prompt_overhead` 贯穿 split + rebalance。

### Tests

- 新增：`test_approximate_model_applies_safety_factor`（D1）、
  `test_format_body_frontmatter_preserved_and_not_sent_to_llm`（D3）、
  `test_format_body_prompt_overhead_wired`（D2）、
  `test_rebalance_keeps_fenced_block_atomic_when_it_fits` + `test_rebalance_respects_prompt_overhead`（D4/D2）。
- 调整：`test_prompt_overhead_*` 改用 gpt-4 隔离开销与安全因子；`test_format_body_preserves_single_newlines`
  补偿现已实测的 prompt 开销。
- 全量：456 passed, 1 skipped。ruff clean。

### Version

- `pyproject.toml`、`src/ask_llm/__init__.py`、`README.md` 升至 2.19.1。

## 2.19.0 (2026-07-16)

P4.5 — `TranslationService` split into per-file collaborators; cross-thread mutable accumulator removed. **P4 (服务层/引擎/导出器收尾) complete.**

### Added

- **`services/text_file_translator.py`** — `TextFileTranslator` owns the text/markdown per-file flow (prepare → split → tasks → checkpointed translate → export). `TextTranslationJob` lives here (alias `_TextTranslationJob` kept on the service for compatibility).
- **`services/notebook_file_translator.py`** — `NotebookFileTranslator` owns the single-notebook flow.
- **`services/translation_options.py`** — shared value types (`TranslationOptions`, `TranslationJobResult`, `TranslationSessionResult`). `TranslationJobResult.results` (new field) carries per-chunk `BatchResult`s.
- RUF001/RUF002 exemptions for the two new modules (Chinese user-facing strings).

### Changed

- **`TranslationService` 824 → 375 LOC**, now an aggregator: resolves inputs, delegates per-file work to the collaborators, and aggregates session results. Presentation helpers, `_accumulate`, and `export_report` behavior preserved byte-for-byte.
- **Cross-thread mutable accumulator removed**: per-chunk results travel inside `TranslationJobResult.results` and are folded into `self._batch_results` only on the main thread (`_accumulate`). Previously worker threads called `list.extend` on shared state (GIL-atomic but semantically racy ordering).
- Compat delegates kept: `service._prepare_text_file`, `service._translate_and_export_text_file`, `_TextTranslationJob`.
- Test patches retargeted to the collaborator modules.

### Tests

- Full suite: 451 passed, 1 skipped.

### Version

- Bumped to 2.19.0 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.9 (2026-07-16)

P4.4 — unified CLI bootstrap (review §P4 item 4, §4.3.2 duplicated pricing block).

### Added

- **`config/cli_session.load_pricing_with_hint()`** — pricing load + standard CLI hint, replacing the byte-identical 6-line pricing blocks in the batch/trans/paper commands.
- **`config/cli_session.bootstrap_command()`** — one-call command preamble composing `load_cli_session` + `load_pricing_with_hint` + `resolve_provider_and_model_or_exit`; returns `(load_result, config_manager, pricing_map, pricing_source, provider, model)`.

### Changed

- `trans` and `paper` commands now use `bootstrap_command()`; `batch` uses `load_pricing_with_hint()` (its interactive model selection doesn't fit the standard provider/model resolution).

### Tests

- Full suite: 451 passed, 1 skipped.

### Version

- Bumped to 2.18.9 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.8 (2026-07-16)

P4.2 — `PaperService` no longer exits the process; statuses replace `typer.Exit` (review §P4 item 2).

### Changed

- **`PaperSessionResult.status`** (new field): `"ok" | "dry_run" | "nothing_to_do" | "failed"` (+ `error`). `PaperService.explain_paper` returns it instead of raising `typer.Exit` on dry-run completion, nothing-to-do, and job failures. The service layer is now typer-free (only docstring mentions remain).
- **`cli/commands/paper.py`** translates statuses to exit codes (`failed` → 1, `dry_run`/`nothing_to_do` → 0).
- **Latent bug fixed**: `typer.Exit` subclasses `RuntimeError` (via click), so the command's `except RuntimeError` handler was swallowing `typer.Exit(0)` and misreporting it as "API error: 0". An `except typer.Exit: raise` guard now precedes it.

### Tests

- Full suite: 451 passed, 1 skipped. Smoke-tested `paper --dry-run` exit code (0, no spurious error output).

### Version

- Bumped to 2.18.8 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.7 (2026-07-16)

P4.1 — shared checkpoint lifecycle in `core/command_runner.py`; batch and translation services migrated; paper retry hardcode removed (review §P4 item 1).

### Added

- **New `core/command_runner.py`** — `run_with_checkpoint(...)`: the single canonical implementation of the create → optional resume load → filter completed → run → merge → mark failed → save → unlink-on-full-success flow, previously copied (with drift) into `batch_service` and `translation_service`. Returns a `CheckpointRunOutcome` (merged results, this-run results, failures, `interrupted` / `all_previously_completed` / `checkpoint_deleted` flags, processor handle).
- **`PaperConfig.retries: int = 3`** (new config field, in `default_config.yml` too) — the paper service's hardcoded `max_retries=3` is gone.

### Changed

- **`batch_service.run_batch_from_config`** and **`translation_service._translate_and_export_text_file`** now delegate to `run_with_checkpoint` (~70 LOC of duplicated lifecycle deleted across both).
- **Drift resolution (canonical choices):**
  - Early return with everything already completed: checkpoint is **kept** (batch behavior); translation previously unlinked it.
  - Unlink happens only on a non-interrupted run with zero failures (both services already agreed).
  - `interrupted` detection uses `getattr(processor, "last_metrics", None)` (fixes a latent AttributeError with light processor fakes).
- Test patches retargeted from `*_service.run_global_batch_tasks` to `core.command_runner.run_global_batch_tasks`.

### Tests

- Full suite: 451 passed, 1 skipped.

### Version

- Bumped to 2.18.7 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.6 (2026-07-16)

P4.6 follow-up — naming corrections from the review (§P4 item 6): `provider_router` → `fallback_chain`, `provider_specs` → `model_limits`.

### Changed

- `utils/provider_router.py` renamed to `utils/fallback_chain.py` (it builds fallback chains; it never routed anything).
- `utils/provider_specs.py` renamed to `utils/model_limits.py` (it loads per-model context/max_output limits).
- Imports updated in `batch_service`, `translation_service`, `paper_service`; `tests/unit/test_provider_specs.py` renamed to `test_model_limits.py`.

### Tests

- Full suite: 451 passed, 1 skipped.

### Version

- Bumped to 2.18.6 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.5 (2026-07-16)

P4.7 — exporter unification (review §P4 item 7).

### Added

- **`BatchResult.project()`** (`core/batch_models.py`) — the single canonical dict projection of a result; `BatchResultExporter._prepare_data` now builds on it instead of hand-assembling per-result dicts.
- **New `core/response_parser.py`** — canonical home of `unwrap_translation_payload` (+ its LaTeX-escape JSON fixer), moved out of `translation_exporter` so any consumer shares one implementation. The old static method remains as a thin shim.
- **New `utils/export_formats.py`** — single extension→format mapping (`detect_export_format`); batch and translation exporters both use it (previously each carried its own copy with drifted defaults).

### Changed

- `TranslationExporter._export_json` now writes via streaming `json.JSONEncoder().iterencode` (no giant in-memory string), matching the batch exporter.

### Tests

- Full suite: 451 passed, 1 skipped.

### Version

- Bumped to 2.18.5 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.4 (2026-07-16)

P4.6 — `EngineAdapter` facade: `llm_engine` is now a single-module private dependency (review §P4 item 6).

### Added

- **New `utils/engine_facade.py`** — the only module importing `llm_engine` (grep invariant verified: `import llm_engine` / `from llm_engine` appears nowhere else in `src/ask_llm`). Exports:
  - `EngineConfigView` (moved from `provider_cache`; re-exported there for backward compatibility) — unwraps the `SecretStr` key exactly once at the HTTP-client boundary.
  - `create_engine_adapter(config, default_model=None)` — fresh adapter creation; accepts `ProviderConfig` or a pre-built view.
  - `load_engine_providers_config()` — the engine's providers.yml catalog (base_url fallback), returning `{}` on any failure instead of the old bare `except Exception: pass` in the loader's hot path.

### Changed

- All six direct `create_provider_adapter` call sites (`cli/commands/{ask,chat,config,format_cmd}.py`, `utils/interactive_config.py`, `utils/provider_cache.py`) now go through the facade.
- `cli/commands/{paper,trans}.py` fail-fast engine presence checks import the facade instead of `llm_engine` directly.
- `config/loader.py` `_convert_providers_format` uses `load_engine_providers_config()` (no more function-local engine import with a silent bare except, review §4.2.4).
- Tests patching `provider_cache.create_provider_adapter` retargeted to `create_engine_adapter`.

### Tests

- Full suite: 451 passed, 1 skipped.

### Version

- Bumped to 2.18.4 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.3 (2026-07-16)

P4.10 — file I/O decoupled from progress rendering (review §P4 item 10).

### Added

- **`FileHandler.read_chunked(path, on_chunk=None)`** and **`FileHandler.write_chunked(path, content, on_chunk=None)`** — progress-free I/O cores taking an `on_chunk(bytes)` callback. tqdm bars (`_read_with_progress` / `_write_with_progress`) are now just one consumer of that callback (`pbar.update`); library/embedded callers can meter progress themselves or ignore it. Byte-accurate accounting (B10) preserved: character-based slicing, byte-based reporting.
- `tests/unit/test_file_handler.py` — 4 tests: byte sums match payload, callbacks optional.

### Tests

- Full suite: 451 passed, 1 skipped (+4 new).

### Version

- Bumped to 2.18.3 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.2 (2026-07-16)

P4.3 — path resolution moved out of the CLI layer (review §P4 item 3).

### Changed

- **New `utils/path_resolver.py`** — `_resolve_trans_input_paths` and `_is_directory_output` now live here. `TranslationService` imports them from `utils` instead of `cli.common` (a service→CLI layer violation). `cli/common.py` re-exports both for backward compatibility (`ask_llm.cli` public surface unchanged).

### Tests

- Full suite: 447 passed, 1 skipped.

### Version

- Bumped to 2.18.2 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.1 (2026-07-16)

P4.9 — console singleton cleanup + non-destructive embedded setup (review §P4 item 9).

### Changed

- **`Console` is a plain class now** — the `__new__`/`_initialized` singleton dance is deleted; the module-level `console = Console()` remains the shared instance (it always was the effective one).
- **`Console.setup(append=False)`** — new `append` parameter. With `append=True` (embedded/library use), existing loguru sinks and the global `extra` config are **kept** (no `logger.remove()`, no `logger.configure(extra=...)`) so the host application's logging is not wiped. Append mode also uses a component-free log format (`_LOGURU_PLAIN_FORMAT`) because host records may not carry `extra["component"]`. Default `append=False` keeps CLI behavior unchanged (reset sinks, set `ask-llm` component).

### Tests

- Full suite: 447 passed, 1 skipped. Smoke-tested append mode: host sink preserved, ask-llm sink added alongside.

### Version

- Bumped to 2.18.1 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.18.0 (2026-07-16)

P4 start — unified error-keyword table (review §P4 item 8). Minor version bump per the review's release plan (P1–P3 each shipped a minor; P4 continues).

### Added

- **New `core/error_keywords.py`** — single canonical rule table `ERROR_KEYWORD_RULES: (keyword → ErrorCategory, transient)`. `ErrorCategory` now lives here (re-exported from `telemetry` for backward compatibility). Rule order preserves the historical classification precedence (auth → rate limit → timeout → content filter → model error → network → validation; transient-but-uncategorized server errors last).
- `tests/unit/test_error_keywords.py` — 7 tests: precedence, per-category classification, UNKNOWN fallback, retry-table derivation, historical-keyword parity, terminal-category invariant.

### Changed

- **`telemetry.classify_error`** delegates to the rule table (`classify_error_message`); the six hand-maintained keyword tuples are deleted.
- **`retry_policy.DEFAULT_TRANSIENT_KEYWORDS`** is derived from the table (`TRANSIENT_KEYWORDS`). It is a superset of the old hardcoded list: rate-limit variants (`rate_limit`, `too many requests`, `throttled`, `quota exceeded`, `insufficient_quota`), timeout variants (`timed out`, `time out`, `deadline exceeded`), and network variants (`connect`, `dns`, `unreachable`, `refused`) are now also retryable. TLS/proxy signatures (`ssl`, `certificate`, `proxy`) stay non-transient (usually misconfiguration). All pre-existing transient keywords remain retryable (parity test).

### Tests

- Full suite: 440 passed, 1 skipped.

### Version

- Bumped to 2.18.0 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.17.5 (2026-07-16)

P3.6 + P3.7 — prompt text externalized; chunk-id convention unified and tested. **P3 (Markdown 单一管线) complete.**

### Added

- **New prompt file `prompts/md-heading-context-batch.md`** — canonical home of the heading context-batch instruction (review §4.4.6 "提示词字符串混进类体"). `HeadingFormatter.context_batch_instruction()` loads it from the package `prompts/` tree (cached); the embedded string remains only as a defensive fallback. Trailing blank line preserved for byte-identical prompts.
- **Chunk-id convention documented on `TextChunk`** (P3.7): every producer — `BinarySplitter`, `plain_text_chunks_by_tokens`, `rebalance_translation_chunks` — emits dense zero-based ids in document order (`0..n-1`); rebalancing may renumber but only to another dense zero-based sequence, so `chunk_id` always indexes the list it came from.
- `TestChunkIdConvention` tests for both producers.

### Tests

- Full suite: 440 passed, 1 skipped (+2 new).

### Version

- Bumped to 2.17.5 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.17.4 (2026-07-16)

P3.5 — `format_service` branch merge + title resume wired end-to-end (review §4.4.6, item 5).

### Added

- **`format_service.format_one(file, format_type=..., **opts)`** — single per-file formatting dispatcher. The title/body branch now lives here exactly once; `run_sequential_format` and `run_parallel_format` both call it (previously the same if/else was copied into both runners, review §4.4.6).
- **Title checkpoint resume in `FormatService.resume_from_checkpoint`** — previously raised `ValueError("标题格式化暂不支持 checkpoint 恢复")`. Now it resumes failed heading batches via `HeadingFormatter.resume_from_checkpoint` (P3.3), re-extracts headings from the source file, merges with `HeadingApplier`, and writes output through the same path as body resume. A heading-count mismatch (source file changed since the checkpoint) raises a clear `RuntimeError` advising a fresh run.

### Changed

- Replaced the outdated `test_resume_title_checkpoint_raises` with `test_resume_title_checkpoint_supported`.
- `run_sequential_format` / `run_parallel_format` lost ~30 LOC of duplicated branching each.

### Tests

- Full suite: 438 passed, 1 skipped.

### Version

- Bumped to 2.17.4 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.17.3 (2026-07-16)

P3.4 — position-aware reassembly for body formatting (review §4.4.4, item 4).

### Added

- **`BodyFormatter._join_chunks_position_aware(parts, spans, original_text, types)`** — consumes the splitter's `TextChunk.start_pos/end_pos` bookkeeping (previously dead weight on the body path) and restores the **exact original inter-chunk whitespace** instead of forcing `\n\n` everywhere. Between two hard-split chunks (`character_split` / `hard_token_split` — contiguous artificial cuts) an empty separator rejoins verbatim with no newline stripping, so split list items / compact tables no longer gain spurious blank lines. Returns `None` when spans don't describe a clean ordered partition (callers fall back to the legacy `_join_chunks`).
- 5 new tests: unit-level join, unclean-span fallback, empty-separator rule, hard-split verbatim rejoin, and an end-to-end `format_body` run asserting no forced blank lines.

### Changed

- `BodyFormatter.format_body` now tries the position-aware join first, falling back to `_join_chunks` (unchanged, still used by `resume_from_checkpoint`, whose checkpoint-rebuilt chunks lack positions).

### Tests

- Full suite: 438 passed, 1 skipped (+5 new).

### Version

- Bumped to 2.17.3 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.17.2 (2026-07-16)

P3.3 — `ChunkedLLMJob` base class; both formatters demoted to thin subclasses; **title checkpoints can now be resumed** (review §4.4.5, item 3).

### Added

- **New `core/chunked_llm_job.py`** — shared orchestration skeleton for chunked LLM jobs: config-fallback helper (`_pick`), prompt resolution (`_resolve_template` + `_load_prompt_from_file` with `@` support), bounded-runner wiring (`_run_units`), checkpoint save (`_save_checkpoint`), and the resume runner (`_retry_failed_units`).
- **`HeadingFormatter.resume_from_checkpoint`** (new) — symmetric with the body side: loads a title checkpoint, re-processes only failed batches, merges by heading ordinal, and re-saves if still failing. Ends the asymmetry where `HeadingFormatter` wrote checkpoints that could never be resumed (review §4.4.6).
- `TestHeadingResume` regression test.

### Changed

- **`BodyFormatter` and `HeadingFormatter` now extend `ChunkedLLMJob`.** Duplicated init/config-fallback blocks, prompt loading, `run_bounded_with_retries` wiring, and checkpoint construction/saving are deleted from both; only work-unit building, per-unit LLM calls, and result assembly remain in the subclasses. Behavior unchanged on the forward path.
- `md_body_formatter.py` 450 → 412 LOC; shared skeleton extracted to 182 LOC base.

### Tests

- Full suite: 433 passed, 1 skipped (+1 new).

### Version

- Bumped to 2.17.2 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.17.1 (2026-07-16)

P3.2 — budget-pluggable `BinarySplitter`; dead char-based splitters deleted (review §4.4.2, item 2).

### Added

- **New `core/binary_splitter.py`** — the single split algorithm (heading/paragraph binary strategy, fence-aware, display-math merge) now takes a `BudgetPolicy`. `TokenBudget(model, max_tokens, prompt_overhead=0)` budgets **prompt + content**: per-chunk content cap is `max_tokens - prompt_overhead` (review §4.4.4: large template + near-full context could overflow with a content-only budget).
- `MarkdownTokenSplitter(model, max_chunk_tokens, prompt_overhead_tokens=0)` — new optional overhead parameter; the class is now a thin compat wrapper delegating to `BinarySplitter(TokenBudget(...))`. Existing two-arg callers unchanged.
- `tests/unit/test_binary_splitter.py` — 12 tests: overhead budget math, fence integrity (intact when it fits, hard-split as documented last resort), budget compliance of every chunk, wrapper/impl parity.

### Removed

- **Char-based splitters (dead in production)**: `MarkdownSplitter`, `PlainTextSplitter`, and `TextSplitter.create_splitter` from `core/text_splitter.py` (629 → 71 LOC; kept `TextChunk` + `TextSplitter` base with `detect_file_type`). Production used only the token splitter; the char classes lived only in tests and re-exports.
- `core/__init__.py` no longer exports the deleted classes; exports `BinarySplitter`, `BudgetPolicy`, `TokenBudget` instead.

### Changed

- `tests/unit/test_text_splitter.py` rewritten to cover the remaining primitives (`TextChunk`, `detect_file_type`).
- `tests/integration/test_trans.py` splitting flows migrated from `create_splitter` (char budget) to `MarkdownTokenSplitter` (token budget).

### Metrics

- Splitter-pair LOC: ~935 (two ~80%-duplicate implementations) → 564 total, of which the algorithm exists exactly once (`binary_splitter.py`); `text_splitter.py` and `markdown_token_splitter.py` are now primitives + a 64-line compat wrapper.

### Tests

- Full suite: 432 passed, 1 skipped (+13 new, −12 removed).

### Version

- Bumped to 2.17.1 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.17.0 (2026-07-16)

P3 start — single Markdown structure parser (review §4.4, item 1). Minor version bump per the review's release plan (P1–P3 each ship a minor).

### Added

- **New `core/markdown_structure.py`** — `MarkdownStructure.parse(text)` produces, in one pass: code-fence ranges (unclosed fence extends to EOF), YAML frontmatter range (only a `---` block at offset 0), and heading spans with levels. Headings inside fences **or frontmatter** are never real headings. Canonical `HEADING_PATTERN` / `CODE_FENCE_PATTERN` now live here (previously defined identically in three modules).
- **Frontmatter protection (new)** — a `# foo` inside YAML frontmatter is no longer treated as a heading by the heading formatter or the token splitter.
- `tests/unit/test_markdown_structure.py` — 13 tests: fence pairing/unclosed/tildes, frontmatter detection/exclusion, heading levels/positions, `is_protected`, and consumer-equivalence checks.

### Changed

- **`HeadingExtractor`** (`md_heading_formatter.py`) delegates fence-range and heading scanning to `MarkdownStructure`; `_find_code_block_ranges` kept as a thin compatibility shim. `HeadingMatch` output unchanged.
- **`MarkdownTokenSplitter`** (`markdown_token_splitter.py`) consumes `MarkdownStructure` in `split()`; `_find_code_fence_ranges` kept as a thin compatibility shim. Split algorithm unchanged.
- Both modules re-export `HEADING_PATTERN` / `CODE_FENCE_PATTERN` from the canonical module for backward compatibility.

### Tests

- Full suite: 431 passed, 1 skipped (+13 new).

### Version

- Bumped to 2.17.0 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.16.17 (2026-07-16)

P2 final — config provenance. Every config leaf now records which layer supplied its final value; `ask-llm config show --debug-config` reports it per key (review §4.2.4 "provenance 误导").

### Added

- **`LoadResult.provenance: dict[str, str]`** — dotted key path → source label (`package default (<path>)`, `providers.yml (<path>)`, `<user config path>`, or `env:<VAR_NAME>`). Layers are recorded lowest-to-highest precedence, so each label names the layer that actually won the key. Key paths use raw config-file naming (e.g. `providers.deepseek.base_url`, before the `api_*` conversion).
- **`config/merge.record_leaves`** — provenance recording helper.
- **`--debug-config` per-key value-source report**, grouped by source with key counts.
- `_load_providers_yml` now also returns the source path it loaded from.
- New test `test_provenance_records_winning_layer`.

### Changed

- `_apply_env_overrides(data, provenance=None)` records applied overrides as `env:<VAR_NAME>` entries.

### Tests

- Full suite: 418 passed, 1 skipped. CLI smoke-tested `config show --debug-config` with an env override.

### Version

- Bumped to 2.16.17 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.16.16 (2026-07-16)

P2 structural — `config/loader.py` split by responsibility (review §4.2.4). No behavior change.

### Changed

- **`config/loader.py` 613 → 311 LOC**, now only orchestration: path resolution, YAML I/O, layer merge order, provider format conversion, single-pass validation.
- **New `config/env.py`** (177 LOC) — `resolve_env_vars` (`${VAR}` expansion), `ENV_TO_CONFIG` mapping, `_apply_env_overrides`, `_parse_env_value`, and the P2.7 conflicting-env warnings.
- **New `config/merge.py`** (45 LOC) — `_deep_merge` layered merge.
- **New `config/providers_catalog.py`** (120 LOC) — `providers.yml` candidate paths + runtime-field extraction (`_load_providers_yml`).
- `utils/pricing.py` and `utils/provider_specs.py` now import `resolve_env_vars` from `ask_llm.config.env` (its real home) instead of `ask_llm.config.loader`.
- Tests that patched `ask_llm.config.loader.logger` for env-conflict warnings now patch `ask_llm.config.env.logger`.

### Tests

- Full suite: 417 passed, 1 skipped.

### Version

- Bumped to 2.16.16 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.16.15 (2026-07-16)

P2 security — API keys are now `SecretStr` at rest. Keys stay masked in `repr()`, logs, and `model_dump(mode='json')`; the plain value is unwrapped exactly once at the llm_engine HTTP-client boundary.

### Security

- **`ProviderConfig.api_key` is now `pydantic.SecretStr`** (default `SecretStr("")`). Plain strings are coerced automatically, so YAML loading, CLI overrides, and existing constructors keep working. The unresolved-placeholder/empty-key load-time warnings are unchanged (the validator unwraps the secret for inspection and no longer interpolates the raw value into the warning text).

### Added

- **`ProviderConfig.get_api_key() -> str`** — the one sanctioned way to get the plain key (for provider client construction).
- **`utils.provider_cache.EngineConfigView`** — plain-attribute view handed to `llm_engine.create_provider_adapter`, which reads `config.api_key` as a plain string via `getattr`. Unwraps the key once and re-masks it in `__repr__`. All six `create_provider_adapter` call sites (`cli/commands/{ask,chat,config,format_cmd}.py`, `utils/interactive_config.py`, and the adapter cache itself) now pass this view instead of the raw `ProviderConfig`.
- **`api_key_is_missing_or_unresolved` accepts `str | SecretStr | None`** so all existing gate call sites work unchanged.
- New test `test_api_key_masked_in_repr_and_json_dump`.

### Changed

- `cli/commands/config.py` API-key-not-configured check now uses `api_key_is_missing_or_unresolved` (the old `pc.api_key == "your-api-key-here"` string comparison does not work against `SecretStr`).
- Tests comparing `config.api_key` to plain strings now compare `get_secret_value()`.

### Tests

- Full suite: 417 passed, 1 skipped. Smoke-tested the real load path: `SecretStr` at rest, masked repr, plain `str` key at the engine boundary.

### Version

- Bumped to 2.16.15 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.16.14 (2026-07-16)

P2 structural — single configuration object. `UnifiedConfig` now absorbs the provider section; `AppConfig` is derived from it instead of being validated separately from the same YAML dict.

### Changed

- **`UnifiedConfig` gains `default_provider`, `default_model`, and `providers: dict[str, ProviderConfig]`** (`config/unified_config.py`). It is now the single configuration object for the whole application; the provider-facing `AppConfig` is a derived view sharing the same validated `ProviderConfig` values.
- **`ConfigLoader.load` validates once.** Previously the same raw dict was validated twice — `UnifiedConfig.model_validate(data)` (silently ignoring the provider keys) and `_parse_app_config(_convert_providers_format(data))`. Now `_convert_providers_format` output is merged into the data and a single `UnifiedConfig.model_validate` pass validates everything; `AppConfig` is built by the new `_app_config_from_unified` helper (which keeps the "no default_provider → first provider + warning" fallback). The old `_parse_app_config` double-validation path is removed.
- Error message on validation failure changed from "Invalid provider configuration" to "Invalid configuration" (it now covers all sections, not just providers).

### Tests

- Full suite: 416 passed, 1 skipped. Smoke-tested the real load path (`ConfigLoader.load()` with package default + `providers.yml`): app and unified views agree on default provider/model.

### Version

- Bumped to 2.16.14 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.16.13 (2026-07-16)

P2 structural — first step of the config-object merge: `ConfigManager` now carries the unified config alongside `AppConfig`, fixing a production-crashing latent bug (B12).

### Fixed

- **B12 — `ConfigManager.unified_config` did not exist (AttributeError).** `core/global_batch_runner.py` and `utils/notebook_translator.py` read `config_manager.unified_config.rate_limits` on the trans/paper/batch hot path, but `ConfigManager` never defined the attribute — any real (non-mocked) run would crash with `AttributeError: 'ConfigManager' object has no attribute 'unified_config'`. Tests passed only because they used `MagicMock` or monkeypatched the attribute.

### Changed

- **`ConfigManager(app_config, unified_config=None)`** — new optional constructor arg and read-only `unified_config` property. Both production construction sites (`config/cli_session.py`, `cli/commands/format_cmd.py`) now pass `load_result.unified_config`, so rate limits actually reach `GlobalBatchProcessor`. Single-arg constructions (tests, tooling) remain valid.

### Tests

- New `test_unified_config_wiring` regression test in `tests/unit/test_config.py`. Full suite: 416 passed, 1 skipped.

### Version

- Bumped to 2.16.13 in `pyproject.toml`, `src/ask_llm/__init__.py`, `README.md`.

## 2.16.12 (2026-07-15)

P2 continuation — complete `get_config()` de-globalization. All remaining raising `get_config()` call sites now fall back to built-in defaults, so the core library can be used without an active CLI config. Also fixed a latent B10 infinite-loop bug exposed by the fallback tests.

### Changed

- **P2 — remaining `get_config()` sites migrated to `get_config_or_none()` with defaults.** Replaced raising calls in:
  - `utils.file_handler` (`chunk_size`, `tqdm_ncols`, `default_output_suffix`)
  - `core.format_markdown_file` (`formatted_suffix`)
  - `core.md_heading_formatter` (`format_heading` defaults)
  - `core.processor` (`default_prompt_template`)
  - `core.md_body_formatter` (`format_body` defaults)
  - `core.text_splitter` (`max_chunk_size`)
  - `services.format_service` (`formatted_suffix`)
  - `core.paper_explain_pipeline`, `core.paper_explain`, `utils.prompt_resolver` (`project_root_markers`)
  Each module now carries private `_DEFAULT_*` constants matching `default_config.yml`, so the code works as a library even when `set_config()` was never called. `config.context.get_config()` is retained for callers that truly require an active config.

### Fixed

- **B10 — latent infinite loop in `_write_with_progress` for multibyte text.** The previous byte-total / char-increment mismatch could make `written` (chars) lag `total` (bytes) and slice an empty chunk forever. The writer now slices by characters (preserving UTF-8 boundaries) while advancing a separate byte counter, so the loop always terminates and the progress bar stays accurate. Added safety `break` on empty chunk.
- **Pre-existing RUF012 in `text_splitter.py`** — `HEADING_LEVELS` is now annotated `ClassVar[list[int]]`.

### Tests

- Updated `tests/unit/test_format_service.py` patch targets from `get_config` to `get_config_or_none`. Full suite: 415 passed, 1 skipped.

### Version

- 2.16.11 → 2.16.12

## 2.16.11 (2026-07-14)

B10 + B11 — last two correctness bugs from ARCHITECTURE_REVIEW.md §5. **All 11 load-bearing bugs are now fixed.**

### Fixed

- **B10 — write-progress bar overshot 100% on multibyte text.** `FileHandler._write_with_progress` set the bar `total` to the *character* count but incremented by UTF-8 *byte* length, so CJK text drove the bar past 100%. Total is now the byte length (`len(content.encode("utf-8"))`), matching the increments. (The read path was already correct — byte total from `stat().st_size`.) §4.5.7 / B10.
- **B11 — silent checkpoint residue on full success.** `format_service.resume_from_checkpoint` wrapped `os.remove(checkpoint)` in `except OSError: pass`, so a failed removal was invisible while the user saw "全部完成". It now emits a warning naming the leftover checkpoint path (and that it can be deleted manually). §5 / B11.

### Tests

- Added `test_write_progress_total_is_bytes_for_multibyte` (B10) and `test_resume_body_checkpoint_remove_failure_warns` (B11). 415 passed, 1 skipped.

### Version

- 2.16.10 → 2.16.11

## 2.16.10 (2026-07-14)

P2.6 — relocate `paper_explain_pipeline` out of `config/`. Internal module move; no CLI surface change.

### Changed

- **P2.6 — `paper_explain_pipeline.py` moved `config/` → `core/`.** The 453-LOC module is paper-explain domain logic (7 nested pydantic models, pipeline parsing), not configuration — it lived in `config/` only because it reads a YAML at startup. Now at `ask_llm.core.paper_explain_pipeline`. Its lazy `get_config()` read is unchanged. Importers (`core/paper_explain`, `services/paper_service`, two tests) retargeted. ARCHITECTURE_REVIEW.md §4.2.6.

### Version

- 2.16.9 → 2.16.10

## 2.16.9 (2026-07-14)

P2 (config de-globalization, incremental) — `TokenCounter` no longer requires a loaded config. Library/embedding hardening.

### Fixed

- **`TokenCounter._get_encoding` no longer crashes without a config.** The hot path called `get_config()` (which raises `RuntimeError` when no config is loaded) for empty / unknown model names. It now uses `get_config_or_none()` and falls back to `cl100k_base` (the project's common default across `ENCODING_MAP`), so token counting is usable in programmatic contexts that never call `set_config`. ARCHITECTURE_REVIEW.md §4.2.3.

### Tests

- Added `test_get_encoding_falls_back_when_no_config`. Fixed a pre-existing `C416` lint in the B2 approximate-token test. 413 passed, 1 skipped.

### Version

- 2.16.8 → 2.16.9

## 2.16.8 (2026-07-14)

P2.7 — surface silent duplicate env-var mappings. First P2 (config) step. No CLI surface change.

### Fixed

- **P2.7 — conflicting env overrides now warn.** Two env vars can map to the same config key (e.g. `ASK_LLM_TRANSLATION_THREADS` and `ASK_LLM_TRANSLATION_MAX_CONCURRENT_API_CALLS` both → `translation.max_concurrent_api_calls`). Previously the apply loop overwrote silently in dict-iteration order, so which one won was accidental. `_apply_env_overrides` now detects when multiple *set* env vars target the same key and logs a warning naming the winner (last in `ENV_TO_CONFIG` order). Behaviour is otherwise unchanged (last still wins); the warning just makes it visible.

### Added

- `ask_llm.config.loader._duplicate_env_targets` and `_warn_conflicting_env_overrides`.

### Tests

- Added `test_conflicting_env_overrides_warns_and_last_wins` and `test_single_env_override_does_not_warn_conflict`. 412 passed, 1 skipped.

### Version

- 2.16.7 → 2.16.8

## 2.16.7 (2026-07-14)

P1.3 (substantial) — extract `TaskExecutor`. Internal refactor; no CLI surface change. Third and largest step of the `GlobalBatchProcessor` god-class split.

### Added

- `ask_llm.core.task_executor.TaskExecutor` — executes a single provider/model attempt: rate-limit acquire, adapter lookup, streaming collection (via `stream_and_collect`), `RequestMetadata` construction, progress updates, and the batch-wide auth-error log de-duplication. Holds the `verbose` / `stream_api` / auth-error state previously on the god class.
- `paper_request_timeout_seconds` and `update_global_task_progress_failed` moved into `task_executor` (consumed there; the former is also used by the provider cache) to avoid a circular import.

### Changed

- `GlobalBatchProcessor` shrank to a lean coordinator: 720 → 347 LOC (834 → 347 across all three P1.3 steps). `_process_single_global_task` (the B1 escalation) now delegates one-config attempts to `self._task_executor.try_run_with_config`. A pass-through `_auth_error_logged` property preserves the `translation_service` inspection.
- `provider_manager` now lazy-imports `paper_request_timeout_seconds` from `task_executor`.

### Tests

- Added `test_task_executor.py` (rate-limit-timeout failure, auth-error dedup flag, missing-provider failure). Retargeted `test_batch_processor` patches to `ask_llm.core.task_executor` (the moved code). 410 passed, 1 skipped.

### Version

- 2.16.6 → 2.16.7

## 2.16.6 (2026-07-14)

P1.3 (partial) — extract `ProgressPresenter`. Internal refactor; no CLI surface change. Second step of the `GlobalBatchProcessor` god-class split.

### Added

- `ask_llm.core.progress_presenter.ProgressPresenter` (+ `NullProgressPresenter`) — owns the `rich.Progress` instance, the per-task display metadata, and the per-worker-slot bar pool (B6). The worker acquires a slot (relabels the bar), runs, and releases it. `NullProgressPresenter` is a no-op used when progress display is disabled.

### Changed

- `GlobalBatchProcessor.process_global_tasks` no longer builds the `Progress` / slot pool inline; it constructs a presenter and calls `acquire`/`release`/`start`/`stop`. God class shrank 771 → 720 LOC (834 → 720 across both P1.3 steps). Dropped now-unused imports (`queue`, the inline `rich.progress`/`rich.console` lazy imports).

### Tests

- Added `test_progress_presenter.py` (one bar per slot, acquire relabels + release returns slot, null presenter no-op). Updated the B6 + B1 integration tests to patch `ask_llm.core.progress_presenter.Progress` (the construction moved out of `batch_processor`). 410 passed, 1 skipped.

### Version

- 2.16.5 → 2.16.6

## 2.16.5 (2026-07-14)

P1.3 (partial) — extract `StreamCollector`. Internal refactor; no CLI surface change. First step of the `GlobalBatchProcessor` god-class split (ARCHITECTURE_REVIEW.md §7.2 / P1.3).

### Added

- `ask_llm.core.stream_collector.stream_and_collect(...)` — the single streaming + token-collection implementation, extracted out of `GlobalBatchProcessor._stream_and_collect`. Pure function (no instance state); independently unit-testable. The unused `task` parameter was dropped.

### Changed

- `GlobalBatchProcessor` shrank 834 → 771 LOC. The paper and translation-chunk runners now call the module-level `stream_and_collect`. Dropped now-unused imports (`time`, `PROGRESS_UPDATE_INTERVAL`, `Iterator`, `ReasoningChunk`).

### Tests

- Added `test_stream_collector.py` (plain-text concatenation, reasoning separation, progress throttling). 404 passed, 1 skipped.

### Version

- 2.16.4 → 2.16.5

## 2.16.4 (2026-07-14)

P1.7 / B5 — checkpoint survives Ctrl-C. Fixes the "resumable on interrupt" gap (ARCHITECTURE_REVIEW.md §4.1.4 / B5).

### Fixed

- **B5 — Ctrl-C no longer discards all batch progress.** `BoundedRetryRunner` now installs a SIGINT handler (main thread only): on the first Ctrl-C it sets an interrupt flag, stops scheduling new tasks, drains the in-flight tasks to completion, and returns the partial results instead of re-raising `KeyboardInterrupt`. The prior handler is restored immediately, so a second Ctrl-C hard-interrupts. New `RunMetrics.interrupted` flag signals the partial run.
- **`batch` and `trans` services keep the checkpoint on interrupt.** Previously the post-run unlink (`if not new_failed: unlink`) could delete the checkpoint after a partial interrupted run. Both services now check `last_metrics.interrupted`: on interrupt the checkpoint is kept and a resume hint is printed; unlink happens only on a clean, fully-successful run. Existing resume logic already handles partial result sets, so interrupted tasks are re-run on `--resume`.

### Tests

- Added `test_sigint_returns_partial_results_and_drains_inflight` (simulates Ctrl-C mid-run, asserts `interrupted` + partial results + drained in-flight) and `test_normal_run_not_marked_interrupted`. 401 passed, 1 skipped.

### Version

- 2.16.3 → 2.16.4

## 2.16.3 (2026-07-14)

P1.6 — unify `RequestMetadata` construction (B8 root-cause finish). Internal refactor; no CLI surface change.

### Added

- `RequestMetadata.from_execution(...)` classmethod — single factory for the per-request metadata that `batch_processor` (paper + translation-chunk paths) and `processor` (single `ask`) build on every successful call.

### Changed

- **P1.6 — collapsed three duplicate `RequestMetadata(...)` construction sites.** The temperature-resolution ternary (`temperature if temperature is not None else provider.config.api_temperature`) — the exact code path that caused the v2.15.1 adapter dict-vs-object crash — now lives in one place. Per-site differences (how output words/tokens are computed) remain at the call sites.

### Version

- 2.16.2 → 2.16.3

## 2.16.2 (2026-07-14)

P1.1 / B1 — unify retry × fallback into a single shared-budget escalation. Fixes the highest-severity design defect in `docs/ARCHITECTURE_REVIEW.md` (§4.1.3).

### Fixed

- **B1 — retry × fallback call amplification.** The bounded runner and the in-worker fallback chain were two uncoordinated retry layers: when the runner retried a task, the worker re-walked the *entire* fallback chain from the primary, so each task could make up to `(max_retries + 1) × len(fallback_chain)` API calls (e.g. `max_retries=3` × a 3-config chain → up to 12 calls). The fallback chain and the retry budget now share a single escalation of at most `max_retries + 1` attempts: attempt *k* uses `configs[min(k, len-1)]` — a transient failure advances to the next config (or re-tries the last when the chain is shorter than the budget). Per-task API calls are bounded by the retry budget regardless of chain length. Terminal errors (auth, content filter, validation) still short-circuit immediately.

### Changed

- `GlobalBatchProcessor._process_single_global_task` now performs exactly one config attempt per call (previously walked the whole chain). Flat attempt records are threaded across runner retries via a per-run side dict (`attempt_history_by_task`).
- Terminal failures now saturate `result.retry_count = max_retries` so the runner declines to schedule another attempt (replaces the in-worker `break`).

### Behaviour note

- Multi-config fallback tasks now advance the chain on transient failure instead of re-trying the same provider. **Single-config tasks are unchanged** — they retry the same provider up to `max_retries + 1` times, exactly as before. Net effect: lower API cost and gentler rate-limit pressure for multi-provider batches.

### Tests

- Rewrote `test_fallback_succeeds_when_primary_fails` and `test_all_configs_fail_returns_failed` to drive the new escalation via a `_escalate` helper. Added `test_single_config_retries_same_provider_within_budget` and a runner-level `test_process_global_tasks_bounded_calls_with_fallback_chain` asserting `total_calls <= n_tasks × (max_retries + 1)` (the review's P1 acceptance criterion). 397 passed, 1 skipped.

### Version

- 2.16.1 → 2.16.2

## 2.16.1 (2026-07-14)

P1 execution-engine cleanup (internal refactor; no CLI surface change). Begins the P1 phase of `docs/ARCHITECTURE_REVIEW.md`.

### Added

- `BatchStatistics.from_results(results)` classmethod — single source of truth for per-`(provider, model)` batch-statistics aggregation (P1.5).

### Changed

- **P1.5 — collapsed duplicate statistics aggregators.** `batch_service._calculate_statistics` (a byte-duplicate of `batch_processor.calculate_statistics_by_model`) is deleted; both paths now route through `BatchStatistics.from_results`. `calculate_statistics_by_model` is reduced to a thin delegate for import compatibility.
- **P1.7 — removed a duplicate `TYPE_CHECKING` block** in `batch_processor.py` (the `RateLimitConfig` import was declared twice).

### Notes

- P1.7 dead-code audit: `ProviderRetryRegistry.set`, `BoundedRetryRunner.run`, and the `core/batch.py` re-export shim are each retained — all have callers (`.set` and `.run` are exercised by unit tests; `.run` supports reusing a runner instance across batches; the shim is imported by ~20 modules). `ProviderRetryRegistry.set` will be wired into the runner when the `EscalationPolicy` (P1.1) lands.

### Version

- 2.16.0 → 2.16.1

## 2.16.0 (2026-07-14)

Architecture-review P0 stopgap release — fixes seven load-bearing bugs identified in `docs/ARCHITECTURE_REVIEW.md` and tightens the API-key boundary. No CLI surface changes; one internal data-model type change (`BatchResult.attempt_history`).

### Fixed

- **B2 — CJK provider token counts were silently approximate.** `TokenCounter` mapped DeepSeek/Qwen to `cl100k_base`, which undercounts CJK text; chunk sizing against those context windows could overflow. Now warns once per model and applies a configurable safety factor (`APPROX_TOKEN_SAFETY_FACTOR = 0.85`) in `split_hard_by_max_tokens`. `truncate_to_tokens` fallback unified to word-count.
- **B3 — unresolved `${VAR}` API-key placeholders were silent.** `ProviderConfig.validate_api_key` now warns loudly when an `api_key` still carries an unresolved `${...}` placeholder after YAML load. The run-boundary gate (`api_key_gate`) already blocked this on ask/chat/batch; it is now also wired into `run_global_batch_tasks` (covers trans/paper) via a new pure `ensure_resolved_provider_keys` chokepoint.
- **B4 — body splitter cut fenced code blocks mid-fence.** `MarkdownTokenSplitter` is now code-fence aware: headings inside a fence are not used as split points, and long paragraphs containing fences are split at fence boundaries (each fenced block stays atomic). The full `MarkdownStructure` parser lands in P3.
- **B6 — N tasks produced N live progress bars.** `GlobalBatchProcessor` now uses a pool of `min(max_workers, num_tasks)` per-worker-slot bars instead of one bar per pending task. O(workers) bars regardless of batch size.
- **B7 — `BatchResult.attempt_history` was self-referential.** Changed to `list[AttemptRecord]` (flat, acyclic by construction); the v2.15.1 circular-reference crash class is now structurally impossible. New `AttemptRecord.from_result` factory; the manual slice/cycle-guard hacks were removed.
- **B8 — `ProviderAdapterCache.get` was untyped and accepted dicts.** Typed `(config: ProviderConfig | dict) -> LLMProviderProtocol`; the dict path (root of the v2.15.1 adapter dict-vs-object crash) is rebuilt into a `ProviderConfig` and emits `DeprecationWarning`; bad inputs raise `TypeError`.
- **B9 — rate-limit acquire timeout was hardcoded 60s.** New `ProviderRateLimitConfig.acquire_timeout_seconds` (per provider/model); the failure message points at the knob.
- **Secrets — stale credentials lingered after key rotation.** The interactive gate now calls `ProviderAdapterCache.clear()` after applying a rotated key. Full `SecretStr` migration deferred to P2.

### Added

- `APPROX_TOKEN_SAFETY_FACTOR` constant.
- `ProviderRateLimitConfig.acquire_timeout_seconds` field (+ `default_config.yml` docs).
- `ask_llm.utils.api_key_gate.UnresolvedAPIKeyError` and `ensure_resolved_provider_keys`.
- `ask_llm.core.batch_models.AttemptRecord` (moved from `execution_report`; re-exported for compatibility).
- Tests: `test_api_key_gate.py`, `test_markdown_token_splitter.py`; expanded `test_models.py`, `test_utils.py`, `test_rate_limiter.py`, `test_provider_cache.py`, `test_batch_processor.py`, `test_execution_report.py`.

### Changed

- `BatchResult.attempt_history` type changed from `list[BatchResult]` to `list[AttemptRecord]`. External code reading it as `BatchResult`s must switch to the flat fields (`provider`, `model`, `status`, …).

### Version

- 2.15.1 → 2.16.0

### Contributors

- Refactored with assistance from **Claude** (agent).

## 2.15.1 (2026-06-24)

### Fixed

- **`ask-llm trans` 崩溃：`'dict' object has no attribute 'api_temperature'`**。
  - 根因：`ProviderAdapterCache` 为了复用连接，把配置拆成原始字段后重新拼成普通 `dict` 传给 `llm-engine`，但返回的 adapter 的 `config` 也变成了 `dict`；而 `BatchProcessor` / `GlobalBatchProcessor` / `RequestProcessor` 在构造 `RequestMetadata` 时按对象属性访问 `provider.config.api_temperature`，导致翻译/批处理在 API 成功返回后崩溃。
  - 修复：`ProviderAdapterCache` 在创建 adapter 前先组装成真正的 `ProviderConfig` 对象，再传给 `create_provider_adapter`，使 `adapter.config` 保持对象语义，与代码其它路径一致。
- **`ask-llm trans` 保存 checkpoint 时崩溃：`Circular reference detected (id repeated)`**。
  - 根因：`GlobalBatchProcessor._process_single_global_task()` 在设置成功/失败结果的 `attempt_history` 时，把包含结果自身的列表直接赋给 `attempt_history`，形成循环引用；Pydantic `model_dump(mode="json")` 在序列化 checkpoint 时拒绝这种结构。
  - 修复：`attempt_history` 只记录**当前结果之前的尝试**；成功结果保存前面失败的尝试，最终失败结果 likewise 排除自身，保证对象图无环。

### Tests

- 更新 `tests/unit/test_provider_cache.py`：测试配置改用字典，避免 `MagicMock` 对象触发 `ProviderConfig` 校验失败。
- 更新 `tests/unit/test_batch_processor.py::test_build_provider_cache_includes_fallbacks`：使用真实的 `ProviderConfig` 作为 `get_provider_config` 的返回值。

### Version

- 2.15.0 → 2.15.1

### Contributors

- Fixed with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.15.0 (2026-06-24)

### Features

- **Performance optimizations (Phase G)**:
  - New `ask_llm.utils.provider_cache.ProviderAdapterCache`: process-wide LRU cache for llm-engine provider adapters so repeated batch/trans/paper runs reuse the same HTTP client and warm connections.
  - `GlobalBatchProcessor` and batch model validation now use the shared adapter cache.
  - JSON batch exports use `json.JSONEncoder.iterencode()` and stream directly to disk, reducing peak memory for large result sets.
  - Stream collection in `GlobalBatchProcessor` avoids an unconditional `str(chunk)` conversion when chunks are already strings.

### Tests

- Added `tests/unit/test_provider_cache.py` for cache hit/miss, clear, and dict/object config support.
- Added `tests/benchmarks/test_performance.py` with benchmarks for provider-adapter cache access and JSON export (streaming vs `json.dumps`).
- Updated existing tests to patch the cached adapter creation path.

### Documentation

- Updated `README.md` to v2.15.0, added observability/fallback/checkpoint features, `diagnose` command examples, and Contributors section.
- Updated `AGENTS.md` project structure to include `telemetry.py`, `execution_report.py`, `provider_cache.py`, and `diagnose` command; added Observability and Performance section.

### Version

- 2.14.0 → 2.15.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.14.0 (2026-06-24)

### Features

- **Structured observability (Phase D)**:
  - New `ask_llm.core.telemetry` module with `LogContext`, `ErrorCategory`, `classify_error()`, and `should_fallback_for_error()`.
  - `GlobalBatchProcessor` and `BatchProcessor` now inject structured context into all task logs.
  - `BatchResult` gains `error_category` and `attempt_history` for transparent fallback tracking.
  - Fallback chains stop early for terminal error categories (`authentication`, `content_filter`, `validation_error`).
  - New global `--log-format json` option outputs machine-parseable Loguru JSON logs.
- **Execution reports (`--report`)**:
  - `ask-llm batch --report report.json` exports a structured JSON report.
  - `ask-llm trans --report report.json` exports per-chunk attempt histories.
  - `ask-llm paper --report report.json` exports per-section attempt histories.
  - New `ask_llm.core.execution_report` module with `ExecutionReport`, `TaskRecord`, and `AttemptRecord`.
- **New `ask-llm diagnose` command**:
  - Summarizes any execution report: success rate, token usage, provider/model breakdown, failure categories, and failed task details.
  - Warns when failures are caused by terminal error categories where fallback cannot help.

### Changed

- `BatchService`, `TranslationService`, and `PaperService` all support `export_report()`.
- `NotebookTranslator` exposes `last_results` so translation reports can include notebook chunk attempts.
- `console.setup()` accepts a `log_format` parameter for text or JSON log sinks.

### Tests

- Added `tests/unit/test_telemetry.py` for error classification and log context.
- Added `tests/unit/test_execution_report.py` for report generation and serialization.
- Added `tests/unit/test_diagnose_cli.py` for the diagnose command.
- Extended `tests/unit/test_batch_processor.py` with authentication-error fallback termination.

### Version

- 2.13.0 → 2.14.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.13.0 (2026-06-24)

### Features

- **Provider fallback chain**: tasks can now retry with alternate providers/models when the primary fails.
  - `BatchTask` gained `fallback_model_configs` for an ordered fallback chain.
  - `ProviderConfig` gained `fallback_to` with `FallbackConfig` entries.
  - New `ask_llm.utils.provider_router.build_fallback_chain()` resolves fallbacks from app config.
- **`GlobalBatchProcessor` fallback execution**: `_process_single_global_task` now tries the primary config and each fallback until one succeeds.
- **`--fallback/--no-fallback` CLI flag**: added to `ask-llm batch`, `ask-llm trans`, and `ask-llm paper` (default: enabled).

### Changed

- `BatchService.run_batch_from_config` accepts `use_fallback` and populates task fallback chains.
- `TranslationService` and `PaperService` accept `app_config` and populate fallback chains for text/markdown and notebook translation tasks.
- `NotebookTranslator` accepts `fallback_configs` and applies them to notebook chunk tasks.
- `build_paper_explain_task` accepts `fallback_model_configs`.

### Fixed

- Resolved a top-level circular import between `translation_service.py` and `cli.app` by moving CLI helper imports into `translate_files()`.

### Tests

- Added `tests/unit/test_batch_processor.py` for fallback execution paths.
- Added `tests/unit/test_translation_service.py` for translation fallback wiring.
- Extended `tests/unit/test_batch_service.py` with fallback chain application tests.

### Version

- 2.12.0 → 2.13.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.12.0 (2026-06-24)

### Features

- **Generic checkpoint framework**: added `BaseCheckpoint` and `BatchCheckpoint` for resumable batch/translation workflows.
- **`ask-llm batch --resume`**: batch runs now persist a checkpoint (`<config>.checkpoint.json`) and can resume from it, skipping completed tasks.
- **`ask-llm trans --resume`**: per-file translation checkpoints (`<output>.trans_checkpoint.json`) allow resuming long document translations from failed chunks.

### Changed

- `BatchService` manages checkpoint save/load/merge during batch runs.
- `TranslationService` manages per-file checkpoints during text/markdown translation.
- Checkpoints are saved atomically via a temporary file and `replace()`.

### Tests

- Added `tests/unit/test_checkpoint.py` for generic checkpoint persistence.
- Added `tests/integration/test_batch_checkpoint.py` for batch resume behavior.
- Added `tests/integration/test_trans_checkpoint.py` for translation resume behavior.

### Version

- 2.11.0 → 2.12.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.11.0 (2026-06-24)

### Features

- **Complete Service layer**: added `AskService`, `BatchService`, and `FormatService` under `ask_llm.services/`, moving single-request, batch export/statistics, and format resume logic out of the CLI commands.

### Changed

- `ask.py` business logic moved to `AskService`; CLI now focuses on argument parsing, streaming UX, and exit codes.
- `batch.py` export/statistics printing moved to `BatchService` (`BatchExportResult`, `print_statistics`, `export_results`).
- `format_cmd.py` `--resume` handling moved to `FormatService.resume_from_checkpoint()`.
- Services no longer call `typer.Exit`; they raise `ValueError` / `RuntimeError` and let CLI commands convert to user-facing messages and exit codes.
- Updated `AGENTS.md` Service layer documentation with `AskService` example and exception contract.

### Tests

- Added `tests/unit/test_ask_service.py` covering input loading, prompt normalization, dry-run, and output path resolution.
- Added `tests/unit/test_batch_service.py` covering statistics printing and single/separate/split export modes.
- Added `tests/unit/test_format_service.py` covering body checkpoint resume and title-mode rejection.

### Version

- 2.10.0 → 2.11.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.10.0 (2026-06-24)

### Features

- **Service layer extraction**: introduced `TranslationService` and `PaperService` under `ask_llm.services/`, moving core orchestration out of `trans.py` and `paper.py` CLI modules.
- **Unified provider/model resolution**: added `resolve_provider_and_model_or_exit()` in `ask_llm.config.cli_session`, used by `ask`, `chat`, `trans`, and `paper` commands.
- **Runner metrics**: `BoundedRetryRunner.run_with_metrics()` returns `RunMetrics` (total/successful/failed/retried, latency), surfaced through `GlobalBatchProcessor.last_metrics` and translation session totals.
- **Rate-limiter visibility**: `GlobalRateLimiter.acquire()` now logs a warning when it waits for a token, including configured RPM/burst and a tuning hint.

### Changed

- `trans.py` reduced from ~696 lines to ~175 lines; `paper.py` reduced from ~574 lines to ~175 lines.
- `ASK_LLM_TRANSLATION_THREADS` now maps directly to `translation.max_concurrent_api_calls`, the field actually used by `trans`.
- `mypy` is now a required CI gate (`continue-on-error: true` removed).

### Fixed

- Resolved 14 remaining `mypy` errors across `utils/console.py`, `config/loader.py`, `utils/token_counter.py`, `config/paper_explain_pipeline.py`, `core/chat.py`, `cli/commands/ask.py`, `core/batch_processor.py`, and `core/paper_explain.py`.
- Fixed `ReasoningChunk` handling in streaming paths so token counting and output joining receive `str` content.

### Tests

- Added unit tests for `resolve_provider_and_model_or_exit()`.
- Added `RunMetrics` unit tests covering retries and failures.

### Documentation

- Updated `AGENTS.md` with the Service layer and updated project structure.

### Version

- 2.9.0 → 2.10.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.9.0 (2026-06-22)

### Features

- **`ask-llm trans` directory output fix**: `-o <dir>` now correctly creates the directory and writes each translated file into it, instead of overwriting the directory path as a single file.
- **`ask-llm trans` cross-file + cross-chunk parallelism**: text and Markdown files are now translated with file-level parallelism (`--max-parallel-files`) while each file keeps chunk-level parallelism (`--threads`).
- **Failure isolation and early per-file export**: each file is saved as soon as its own translation finishes. A failure in one file no longer blocks or invalidates other files; successful files are still written to the output directory.

### Changed

- `--threads` help text now reads "Max concurrent API calls per file".
- `--max-parallel-files` help text now reads "Max files to translate in parallel".
- Internal refactor of `trans.py` into `_prepare_text_file`, `_translate_and_export_text_file`, and `_export_text_file` helpers for clearer per-file lifecycle management.
- Added `_is_directory_output` and `_offset_task_ids` helpers in `ask_llm.cli.common`.

### Tests

- Added integration tests for directory-output heuristics (`_is_directory_output`).
- Added integration tests for task/chunk ID offsetting (`_offset_task_ids`).
- Added `TestTransPerFileBatching` to verify each file gets its own batch call and that a failing file does not block others.

### Version

- 2.8.0 → 2.9.0

### Contributors

- Designed and implemented with assistance from **kimi-code** (agent) and **kimi-k2.7** (model).

## 2.8.0 (2026-06-19)

### Features

- **Optional non-streaming API for translation**: new `--stream-api / --no-stream-api` flag on `ask-llm trans`. Non-streaming mode reduces per-token overhead and is recommended for batch throughput; streaming remains the default for interactive use.
- **tiktoken encoding cache**: `TokenCounter` now caches `Encoding` objects by encoding name, eliminating repeated `tiktoken.get_encoding()` calls during splitting, rebalancing, and statistics.
- **Global per-provider rate limiter**: new `GlobalRateLimiter` limits concurrent API requests per provider/model across files and `GlobalBatchProcessor` instances, reducing 429 rate-limit retries and improving tail latency.

### Changed

- **Default translation concurrency reduced**: `translation.threads` and `translation.max_concurrent_api_calls` lowered from `32` to `12` to match the new rate limiter and avoid provider throttling.
- **Version**: 2.7.5 → 2.8.0

### Contributors

- Designed and implemented with assistance from **Kimi CLI** (agent) and **kimi-k2.7** (model).

## 2.7.5 (2026-05-29)

### Fixes

- **`ask-llm format --type title` no longer formats headings inside code blocks**.
  - `HeadingExtractor` now detects Markdown code fences (`` ``` `` and `~~~`) and skips any headings that appear within code block ranges.
  - This prevents LLM from reformatting example Markdown headings inside `` ```md `` or other fenced code blocks, which was an unintended side effect.
  - Handles both closed and unclosed code blocks (unclosed blocks are treated as code until end of file).

### Contributors

- Fix designed and implemented with assistance from **Kimi CLI** (agent) and **kimi-k2.6** (model).

## 2.7.4 (2026-05-29)

### Features

- **New English prompt templates**: Added `md-heading-format_en.md` and `md-body-format_en.md` for English Markdown formatting workflows.
- **Enhanced Chinese prompt templates**:
  - `md-body-format.md`: Added explicit rules for Chinese punctuation, paragraph splitting for long content, LaTeX symbol fixes, and math formula spacing in tables (`|x|` → `\vert x \vert`).
  - `tech-paper-trans.md` & `tech-paper-trans-compact.md`: Added instructions to fix malformed formulas and enforce spacing around inline math in Chinese text.
- **Provider model updates (`providers.yml`)**:
  - Added `deepseek-v4-flash` (1M context, 384K output) and `deepseek-v4-pro` (1M context, 384K output) with pricing and capability metadata.
  - Improved numeric readability with underscore separators (`128_000` instead of `128000`).
- **Default configuration tuning (`default_config.yml`)**:
  - Increased translation concurrency: `threads` / `max_concurrent_api_calls` from `20` → `32`.
  - Increased translation chunk size: `max_chunk_tokens` from `3000` → `6000`, `min_chunk_merge_tokens` from `1500` → `3000`.
  - Increased formatting throughput: `format_heading.batch_size` from `80` → `160`, `format_body.concurrency` from `8` → `32`.
  - Increased paper explain concurrency: `paper.concurrency` from `20` → `32`.

### Contributors

- Feature designed and implemented with assistance from **Kimi CLI** (agent) and **kimi-k2.6** (model).

## 2.7.3 (2026-05-21)

### Features

- **Format command retry and checkpoint recovery**: `ask-llm format` now gracefully handles API timeouts and failures.
  - **Per-chunk/batch retry**: Failed API calls are automatically retried with exponential backoff (`retry_delay * 2^attempt`, capped at `retry_delay_max`). Configurable via `--retries` / `--retry-delay` / `--retry-delay-max` CLI flags or `default_config.yml`.
  - **Failure fallback**: After all retries are exhausted, failed chunks retain their original content while successful chunks keep their formatted results. The merged output is still saved.
  - **Checkpoint persistence**: When chunks fail, a checkpoint file (`.body_checkpoint.json` / `.title_checkpoint.json`) is saved next to the source file, containing the full context needed to resume.
  - **Resume support**: `ask-llm format --resume <checkpoint.json>` re-processes only the failed chunks and merges with previous successful results. Automatically deletes the checkpoint when all chunks succeed.
  - **New CLI flags**: `--retries`, `--retry-delay`, `--retry-delay-max`, `--resume`.
  - **New config fields**: `format_body.retries`, `format_body.retry_delay`, `format_body.retry_delay_max`, `format_heading.retries`, `format_heading.retry_delay`, `format_heading.retry_delay_max`.

- **Directory recursion depth control**: `ask-llm format ./dir --max-depth N` limits how many levels of subdirectories to scan for Markdown files. `0` means only the top-level directory.

### Refactors

- **`BodyFormatter.format_body()`**: Now returns `BodyFormatResult` (dataclass with `text`, `stats`, `failed_chunks`, `checkpoint_path`) instead of `(str, stats)` tuple.
- **`HeadingFormatter.format_headings()`**: Now returns `HeadingFormatResult` (dataclass with `formatted_headings`, `stats`, `failed_batches`, `checkpoint_path`) instead of `List[str]`.
- **New `format_checkpoint.py` module**: Centralized checkpoint serialization/deserialization with `FormatCheckpoint`, `FailedChunkInfo`, `SuccessfulChunkInfo` data classes.

### Contributors

- Feature designed and implemented with assistance from **Kimi CLI** (agent) and **kimi-k2.6** (model).

## 2.7.2 (2026-05-21)

### Features

- **Enhanced format body logging**: `ask-llm format --type body` now provides detailed per-chunk and aggregate token consumption information.
  - Start of formatting: logs model name, total document tokens, number of chunks, and concurrency.
  - Per-chunk start: logs chunk index, estimated tokens, and position.
  - Per-chunk completion: logs chunk index, input/output tokens, and latency.
  - Completion summary: logs total input/output tokens and total latency for all chunks.
  - CLI output: shows per-file token consumption and a final aggregate summary.

### Fixes

- **Eliminated spurious API key warnings**: Environment variable resolution for unused providers (e.g., `KIMI_CODE_API_KEY` when using `--provider aliyun`) no longer emits `WARNING` logs. Both `ask_llm` and `llm-engine` now log missing env vars at `DEBUG` level only.
- **Aliyun timeout increased**: Added `timeout: 300.0` to the `aliyun` provider in `providers.yml` to accommodate slower response times from Qwen models.

### Refactors

- **`BodyFormatter.format_body()`**: Now returns `(str, BodyFormatStats)` tuple instead of just `str`, enabling callers to aggregate token statistics across files.
- **`FormatMarkdownOutcome`**: Extended with `total_input_tokens`, `total_output_tokens`, and `total_latency` fields.

### Contributors

- Feature designed and implemented with assistance from **Kimi CLI** (agent) and **kimi-k2.6** (model).

## 2.7.1 (2026-05-21)

### Features

- **Auto-load providers from `providers.yml`**: Provider runtime configuration (base_url, api_key, models, default_model, timeout, etc.) is now automatically loaded from `providers.yml`, eliminating the need to duplicate provider settings in `default_config.yml`.
  - New `_load_providers_yml()` in `loader.py` reads provider runtime fields from the first available `providers.yml` (search order: `ASK_LLM_PROVIDERS_YML` > `./providers.yml` > package root > `~/.config/ask_llm/`).
  - `providers.yml` acts as the single source of truth for provider specs; `default_config.yml` only needs to contain overrides or non-provider settings.
  - Added `siliconflow` provider to `providers.yml` with `deepseek-ai/DeepSeek-V4-Flash` model.

### Fixes

- **Provider-specific default_model resolution**: `ConfigManager.get_default_model()` now correctly returns the current provider's own `default_model` (stored as `models[0]`) instead of always falling back to the global `default_model`. This fixes the bug where `--provider siliconflow` would incorrectly use `deepseek-chat` instead of `deepseek-ai/DeepSeek-V4-Flash`.

### Refactors

- **`src/ask_llm/config/default_config.yml`**: Removed all built-in provider definitions (deepseek, kimi-code, ollama). Now contains only general defaults (translation, batch, file, formatting, paper, etc.).
- **`docs/default_config.example.yml`**: Updated to reflect the new configuration architecture and added documentation on provider auto-loading.
- **`providers.yml`**: Unified provider ID naming (`kimi` → `kimi-code`) and added missing `timeout: 120.0` for kimi-code.

### Contributors

- Feature designed and implemented with assistance from **Kimi CLI** (agent) and **kimi-k2.6** (model).


## 2.7.0 (2026-05-21)

### Features

- **Ollama provider support**: Add full Ollama API integration for local LLM inference.
  - New `ollama` provider in `providers.yml` and `default_config.yml` with `qwen3.6` and `qwen3.5` models.
  - No API key required — Ollama provider skips all API key validation gates.
  - `create_provider_from_config()` factory now correctly routes `"ollama"` to `OllamaProvider`.
  - Fix `base_url` for OpenAI SDK sync path: `/v1` suffix needed for `/v1/chat/completions`.
  - Separate `_get_litellm_api_base()` override returning plain host for LiteLLM async path.
  - `ProviderConfig.api_key` relaxed from required to optional (empty string OK) for keyless providers.
  - `loader.py`: handle YAML `api_key: null` → empty string conversion.
  - Interactive config, `config test`, and API key gate all skip Ollama.
  - Dependencies: llm-engine `>=0.2.2` (factory routing and `_get_litellm_api_base()` fixes).

### Contributors

- Feature designed and implemented with assistance from **Claude Code** (agent) and **deepseek-v4-pro** (model).
- llm-engine routing fixes co-authored with Claude Code.

## 2.6.2 (2026-05-19)

### Features

- **`ask-llm format --type body`**: Add markdown body formatting support via LLM. Splits large markdown files into heading-aware chunks, formats each chunk concurrently, and merges results. Supports configurable `max_chunk_tokens` and `concurrency`.

### Fixes

- **body format chunk merging**: Fix markdown elements (headings, images, blockquotes) being glued to preceding content when multiple chunks are merged. The root cause was a combination of paragraph-splitter boundary stripping, per-chunk `.strip()` on LLM output, and empty-separator join. Fixed by:
  - Replacing `.strip()` with `.rstrip()` in `_process_chunk` to preserve leading whitespace (e.g., code block indentation).
  - Introducing `_join_chunks()` which normalizes newlines and ensures a blank line (`\n\n`) between adjacent chunks.

### Contributors

- Feature designed and bug fixed with assistance from **Kimi CLI** (agent) and **kimi-k2.6** (model).

## 2.6.1 (2026-04-17)

### Fixes

- **DeepSeek JSON mode detection**: Fix incorrect `response_format` injection when prompts contain "JSON" in a negative context (e.g., "不允许直接以整段 JSON 呈现主体内容"). The naive `"json" in content.lower()` check matched any mention of JSON, causing DeepSeek Reasoner models to emit raw JSON with chain-of-thought text instead of Markdown. Fixed in `llm-engine` (v0.2.1) by using explicit pattern matching with negation guards and positive request patterns.

- **translation prompt**: Simplify `tech-paper-trans-compact.md` output format instruction by removing verbose JSON prohibition text.

### Contributors

- Fix implemented with assistance from Claude Code (Anthropic).

## 2.6.0 (2026-04-16)

### Fixes

- **progress bar**: Fix overlapping/conflicting progress display when multiple API calls run concurrently.
  - **Root cause**: All concurrent workers shared a single `main_task` progress bar ID. When workers called `progress.update(main_task, description=...)` simultaneously, their updates raced and overwrote each other, causing garbled/overlapping display.
  - **Fix**: Each worker now gets its own progress task ID via `task_to_progress_id` dict mapping. Each concurrent task has a separate progress bar row that updates independently without conflicts.
  - Added `estimate_output_tokens()` helper function to estimate expected output tokens based on task type and input tokens (`paper_explain` → 2x input, `translation` → 1.1x input).
  - Progress bars now show meaningful percentage based on actual output tokens vs estimated total, with Rich `BarColumn`, `TimeElapsedColumn`, and `TimeRemainingColumn`.

### Contributors

- Fix implemented with assistance from Claude Code (Anthropic).

## 2.5.2 (2026-04-15)

### Fixes

- **trans**: Fix missing/corrupted content in translated markdown files with LaTeX.
  - **Root cause 1**: Translation prompt templates did not instruct LLMs to preserve LaTeX `$...$`/`$$...$$` delimiters or to never omit content. LLMs frequently dropped section headers, image link `!` prefixes, and `$` delimiters from math expressions (e.g. `$\mathcal{V}$` → `{V}$`).
  - **Root cause 2**: Markdown splitter and chunk balancer could split at `$$` display-math boundaries, leaving orphaned equations at the start of chunks that LLMs then garbled.
  - **Root cause 3**: When LLMs ignored "no JSON" instructions and wrapped output in `{"translation": "..."}`, the JSON unwrapper failed to parse it because LaTeX backslashes (`\mathcal`, `\beta`) are invalid JSON escapes — raw JSON leaked into the output file.
  - Added `_PRESERVE_INSTRUCTION` to all built-in prompt templates: explicit LaTeX preservation and no-omission rules.
  - Updated `tech-paper-trans-compact.md` and `tech-paper-trans.md` prompt files with same instructions.
  - `MarkdownTokenSplitter._split_by_paragraphs_binary()`: merge `$$` display-math blocks with their preceding paragraph.
  - `chunk_balance._split_by_token_budget()`: same `$$` merge logic.
  - `translation_exporter._unwrap_translation_payload()`: new fallback `_try_parse_json_with_latex_escapes()` that fixes invalid backslash escapes and literal control characters in JSON string values before re-parsing.

## 2.5.1 (2026-04-14)

### Fixes

- **paper explain**: `resolved_section_prompts` now applies `key_resolution` rules before looking up `prompt_files`. This fixes `KeyError: 'No prompt_files entry for section: extra:contents'` (and similar `extra:*` / `appendices:h2:*` keys) when non-standard headings are processed.

## 2.5.0 (2026-04-07)

### Paper explain pipeline

- **Configurable pipeline** (`paper-explain-pipeline.yml` + bundled `paper-explain-pipeline.defaults.yml`): project file is **merged** with defaults; omit keys to inherit. Single source of truth for `prompt_files`, `section_labels_zh`, `heading_match`, `full_prompts`, and `key_resolution`.
- **Multi-template sections** via `section_prompts` (job keys `section:tpl-stem`) and **merged sections** via `section_combos` (job keys `combo:id:tpl-stem`, optional `output_stem` for filenames).
- **CLI** `--pipeline` and `paper.pipeline_config`; `--sections` filters extended for `combo:` and multi-template keys.
- **`src/ask_llm/prompts`** symlink to repo `prompts/` so packaged defaults resolve in dev and wheels.

### Other

- Markdown formatting and path discovery utilities (`format` command-related); tests and config wiring as in repository history for this release.

## 2.4.0 (2026-04-06)

### New Features

- **`ask --system`** - Add system prompt support for one-shot queries. Inject a system message to guide LLM behavior.
  ```bash
  ask-llm ask "What are you?" --system "You are a pirate. Respond in pirate dialect."
  ```

- **`ask --include-reasoning`** - Surface chain-of-thought reasoning from reasoner models (e.g., DeepSeek).
  ```bash
  ask-llm ask "Solve: 12*15" --include-reasoning -m deepseek-reasoner
  ```

- **`ask --dry-run`** - Preview prompt and token/cost estimate without making API calls.
  ```bash
  ask-llm ask input.md --dry-run
  ```

- **`paper --dry-run`** - Preview detected sections with token counts before expensive multi-job runs.
  ```bash
  ask-llm paper -i paper.md --dry-run
  ```

- **`paper --resume`** - Skip already-completed sections when resuming interrupted runs.
  ```bash
  ask-llm paper -i paper.md --resume
  ```

- **`trans --glossary`** - Inject terminology pairs for domain-specific translations.
  ```bash
  ask-llm trans paper.md --glossary glossary.yml
  ```
  Supports YAML (`{src: tgt}` or `[{src: ..., tgt: ...}]`) and JSONL formats.

- **`chat /search`** - Search message history with regex pattern.
  ```
  /search attention
  ```

- **`chat /export`** - Export conversation history to JSON, Markdown, or plain text.
  ```
  /export session.md
  /export session.txt txt
  /export session.json json
  ```

### Implementation Details

- Added `system_prompt` parameter to `process_with_metadata()` and `process()` in `processor.py`
- Added `return_reasoning` support for streaming responses via `iter_process_raw_stream()`
- Added `glossary_pairs` support to `Translator` class with `load_glossary()` static method
- Enhanced chat meta-commands with `/search` and `/export` functionality

## 2.3.0 (2026-04-04)

### Performance Improvements

- **Fixed O(N²) token counting in streaming loops**: `BatchProcessor` and `GlobalBatchProcessor` now count tokens incrementally per chunk instead of re-encoding the entire accumulated response on every stream chunk. This eliminates severe slowdowns on long LLM outputs.
- **Reused provider adapter instances across tasks**: `GlobalBatchProcessor` pre-builds a provider cache before entering the thread pool, cutting per-task connection setup overhead.
- **Improved progress bar UX for large batches**: Replaced "one progress bar per task" with a single overall progress bar, keeping the terminal usable for 100+ task batches.

### Architecture & Quality Improvements

- **Eliminated thread-safety hazard in `GlobalBatchProcessor`**: Worker threads no longer mutate the shared `ConfigManager`. Provider configs are resolved upfront in single-threaded code.
- **Replaced brittle reasoning tuple heuristic with explicit `ReasoningChunk`**: The streaming pipeline now uses a `NamedTuple` for reasoning content, improving type safety and readability.
- **Refactored `batch_processor.py` streaming logic**: Extracted `_stream_and_collect()` helper to remove ~80 lines of near-duplicate code between translation and paper-explain handlers.
- **Fixed provider deep-merge behavior**: User config can now override fields for a single provider without losing all default providers from the package config.
- **Removed dangerous fallback `base_url`**: `loader.py` now raises a clear `ValueError` instead of silently falling back to `https://api.example.com/v1`.
- **Migrated `UnifiedConfig` to native Pydantic parsing**: Removed manual `from_dict()` in favor of `UnifiedConfig.model_validate()`.
- **Hardened `BatchResultExporter` filename sanitization** and fixed a divide-by-zero risk in Markdown statistics.

### Contributors

- Code review and improvements by Claude Code.
