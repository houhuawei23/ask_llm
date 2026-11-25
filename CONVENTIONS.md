# CONVENTIONS.md — ask_llm 唯一权威规范

> **受众**：本仓库的开发者与 AI 协作 agent。与 `README.md` / `AGENTS.md` 冲突时，**以本文为准**。
> 细则（参数、签名、字段定义）以代码为准，本文只写规则与不变式，不写教程；操作命令见
> [`AGENTS.md`](AGENTS.md)，设计原因见 [`docs/architecture.md`](docs/architecture.md)。

## 一、范围

| 内容 | 去向 | 依据 |
|---|---|---|
| Python 源码 | `src/ask_llm/<layer>/`，按分层归位（见 §二） | 违规会被 `tests/test_layering.py` 拦下 |
| Prompt 模板（`.md`）与 paper 管线 YAML | `prompts/`（仓库根）；`src/ask_llm/prompts` 是指向它的 symlink，**不改 symlink 内部** | `pyproject.toml` package-data 从 symlink 打包 |
| 配置示例 | `docs/config.example.yml`（选型默认）、`docs/default_config.example.yml`（行为覆盖） | 对应 `~/.config/ask_llm/` 下两个真实文件 |
| 一次性产出（评审报告、历史设计） | `docs/reports/`，标日期，**写完即冻结不再维护** | 2026-11-20 起；此前产出入 `docs/.archived/` |
| 被取代的旧文档 | `docs/.archived/<date>-<原因>/`，原样保留不删除 | 活文档与存档物理分离 |
| 两边都不进 | API 密钥（任何形式）、生成的结果文件、真实 provider 数据 | 见 §四密钥红线 |

## 二、命名与结构

### 2.1 路径与配置

- **Provider/model 数据的唯一事实源**是 `~/workspace/90_System/API-Providers/providers/`（由 `config/fact_source.py` 直读，mtime 缓存）。仓库内**不得**引入生成目录文件（`providers.yml` 机制已于 2.28.0 删除，不得回退）。
- **配置优先级**（低 → 高）：包内置 default_config.yml < 事实源 < 用户 default_config.yml < `config.yml` < `ASK_LLM_*` 环境变量 < CLI 参数。解析链**无静默兜底**：每次回退打 INFO 日志，缺省值缺失直接报错并列出可选项；新增配置解析不得引入静默 fallback。
- **路径唯一来源**：包内路径用 `@` 前缀解析（`utils/prompt_resolver.py`，项目根由 `project_root_markers` 定位）；禁止硬编码绝对路径。
- 密钥只允许通过环境变量（名字登记在事实源 `provider.yml` 的 `key_env`）；代码与配置文件中出现密钥值即违规。

### 2.2 代码组织（分层与 import 边界）

分层自上而下：`cli` → `services` → 域包（`batch` / `translation` / `mdformat` / `paper`）→ `engine` + `core` / `utils` / `config`。**权威机器可读定义在 `tests/test_layering.py` 的 `FORBIDDEN` 表，本文不复述全表**，只写不变式：

1. `config` 是叶层：不得 import 其上任何层。
2. `utils` / `core` 只能向上依赖 config；`utils.engine_facade` 是通往 provider 适配器的**唯一接缝**（litellm 只在那里被懒加载）。
3. `engine` 拥有执行引擎与执行词汇表（`task_models`）；一切 LLM 调用尝试都以其类型承载。
4. 域包互不依赖，**仅两条特批边**：`translation → batch`、`paper → batch`（都跑在 batch 任务机制上）。依赖消失时 retire 该边（测试会强制检查两条边仍被使用）。
5. `cli` 之下的任何模块不得 import `cli`。
6. 共享逻辑上收：两个以上域需要的逻辑进 `core`（内核脊柱）或 `utils`（基础设施），不在域间互相借。

**服务层契约**：`services/` 只放跨域胶水。服务可以经 `utils.console` 打印进度与摘要（这是 CLI 应用不是库），但**不得 import `typer`/`click`、不得调 `typer.Exit`**，必须返回结构化结果（`*SessionResult`），由 CLI 翻译为退出码。服务抛 `ValueError` / `FileNotFoundError` / `RuntimeError`，由 CLI 转用户文案。

### 2.3 代码风格与测试

- Ruff（格式化 + lint）：line 100、双引号、`target py310`；规则集与 per-file ignores 见 `pyproject.toml [tool.ruff]`（中文全角标点文件已按文件豁免，不改全局规则）。
- 类型注解：函数签名必须注解；可空用 `X | None`；CLI 参数用 `Annotated`；校验用 Pydantic 模型，不手写 dict 校验。
- Docstring：Google 风格（`pyproject.toml [tool.pydocstyle]`）。
- 测试布局 `tests/unit/`、`tests/integration/`，命名 `test_*.py` / `Test*` / `test_*`；**测试绝不能读真实事实源与真实 HOME**——`tests/conftest.py` autouse fixture 已把 `ASK_LLM_PROVIDERS_DIR` 指到 `tests/fixtures/providers/` 并隔离 `HOME`，自定义目录的测试自行 monkeypatch 覆盖。
- 执行链集成测试用 `tests/integration/test_global_runner_e2e.py` 的进程内 fake 适配器模式（mock `create_engine_adapter`），不得真调 API；`config.context` 全局与 `GlobalRateLimiter` 单例每个测试后由 conftest 重置，测试内需要配置时显式 `set_config(...)`。
- 依赖与环境：`pyproject.toml` 是唯一依赖声明（extras：`dev` / `lint` / `security`）；**uv 是唯一环境工作流**：`uv sync --extra dev` 同步环境，`uv run <cmd>` 运行命令与测试，禁止绕过 uv 往其他解释器手工安装；统一质量入口 `./scripts/check_code_quality.sh`。

## 三、流程

- **加命令**：`cli/commands/` 新模块 + `app.py` 注册；服务逻辑放 `services/`（不 import typer，返回结构化结果）；测试进 `tests/unit/`。
- **加 provider / 模型**：只改外部事实源（API-Providers 仓库），ask-llm 下次运行自动拾取；本仓库零改动。
- **加 paper 解读模板**：模板放 `prompts/paper/`；注册进 `prompts/paper-explain-pipeline.yml`（与 `paper-explain-pipeline.defaults.yml` 深合并，省略键取默认）。
- **文档**：新文档先进 `docs/README.md` 地图；一次性产出进 `docs/reports/`（冻结），旧文档移 `docs/.archived/<date>-<原因>/`。

## 四、边界与禁令

- **密钥零入库**：任何密钥值、Authorization 头不得进入代码 / 文档 / 提交；开启 `git config core.hooksPath .githooks`（gitleaks pre-commit）。
- **不改生成产物与 symlink 内部**：`src/ask_llm/prompts` symlink、egg-info、`uv.lock` 不手工编辑。
- **不碰测试隔离**：不得"修复" conftest 的隔离 fixture，不得让测试读真实事实源或真实 `~/.config`。
- **不破坏分层**：import 方向以 `tests/test_layering.py` 为准；新增跨域依赖须符合 §二不变式与两条特批边。
- **不引入静默兜底**：配置解析回退必须打 INFO，缺省缺失必须报错列出可选项。
- **不改外部事实源**：`~/workspace/90_System/API-Providers/` 只读（那是它自己的仓库）。
- git：本目录是独立 git 仓库；提交用 conventional commits（`feat:` / `fix:` / `refactor!:` / `docs:` / `style:` …）。gitignore 红线——密钥、`config.yml` 符号链接、`uv.lock`、本地测试输入（`examples/test_*.md`）不入库。

## 五、变更记录

- 2026-11-25：按三件套模板对齐章节结构；`AGENTS.md` 收敛为目录指针 / 硬性规则 / 验证命令，常见任务流程移入本文 §三；规则全文集中在本文。
