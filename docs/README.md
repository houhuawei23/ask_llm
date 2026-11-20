# docs/ —— 文档地图

> **受众**：所有人。**回答**：想做什么，该看哪篇？
> 文档体系规范：按受众组织、一篇回答一个核心问题、细节以代码为准（不复述参数/字段，
> 权威在 `--help` / docstring / 常量定义）。

## 一、本目录文档

| 文档 | 受众 | 回答的问题 | 何时读 |
|---|---|---|---|
| [architecture.md](architecture.md) | 开发 | 系统为什么这样设计？分层与决策依据？ | **改代码前** |
| [pipelines.md](pipelines.md) | 开发/运维 | 数据怎么流动、质量怎么把守、想扩展怎么做？ | 改链路 / 加功能 |
| [operations.md](operations.md) | 运维（本机） | 日常怎么跑、改动怎么生效、出事怎么排？ | 日常使用 / 排障 |
| [query.md](query.md) | 使用者（人 + agent） | 怎么用 CLI 拿到结果？输出在哪？ | 上手 / 查用法 |

docs/ 之外：

| 文档 | 位置 | 回答的问题 |
|---|---|---|
| 项目门面与快速开始 | [../README.md](../README.md) | 这是什么项目、怎么跑起来 |
| 唯一权威规范 | [../CONVENTIONS.md](../CONVENTIONS.md) | 规则是什么、什么不能做（冲突以它为准） |
| AI 协作约定 | [../AGENTS.md](../AGENTS.md) | AI 操作边界、命令与验证入口 |
| 版本历史 | [../CHANGELOG.md](../CHANGELOG.md) | 每个 release 改了什么 |
| `config.yml` / `default_config.yml` 模板 | [config.example.yml](config.example.yml) / [default_config.example.yml](default_config.example.yml) | 配置项参考（注释即文档） |
| paper 管线注册表 | `prompts/paper-explain-pipeline.yml`（与同目录 `.defaults.yml` 深合并） | 章节识别、模板映射 |
| 参数级细节 | `ask-llm <command> --help`、各模块 docstring | 权威定义，文档只指路 |

## 二、存档与一次性产出

- **`reports/`**：一次性产出（评审报告、历史设计），标日期，**写完即冻结不再维护**。
  现存：[reports/2026-07-19-architecture-review-v2.md](reports/2026-07-19-architecture-review-v2.md)
  （v2.19.0 双视角架构评审与 R0–R4 重构计划，决策论证的出处）。
- **`.archived/`**：被取代的旧文档，原样保留不删除。现存
  `2026-11-20-重写文档体系/`（旧 README / AGENTS / DEVELOPMENT.md——工具教程内容已并入
  AGENTS、operations 与 `--help`；2026-11-20 重写）。
