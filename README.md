# Mnemos

Mnemos 是面向 AI Agent 的记忆服务。它保存原始事件、结构化记忆和向量索引，支持跨会话检索、事实更新、来源追溯及人工纠错。

## 核心功能

- 原始消息先持久化，后台抽取结构化事实并建立向量索引。
- 语义、关键词和时间检索组合召回，保留历史版本与替代关系。
- 模型判断事实支持和对象关联，程序校验来源、作用域、结构及预算。
- 回答携带可核对的来源；管理后台支持反馈、修正和回滚。
- 租户、用户和 Agent 作用域隔离，提供 HTTP API、Python SDK、CLI 和 MCP 接入。

## 快速开始

按[使用、部署与排障](docs/GETTING_STARTED.md)配置 `.env`，再构建并启动服务：

```bash
docker compose up -d --build
```

进入管理后台创建租户并取得接入密钥，再通过 [SDK](sdk/README.md)、[MCP](mnemos/mcp/README.md)、CLI 或 HTTP API 写入和召回记忆。HTTP 接口以运行中的 `/docs` 为准，CLI 参数以 `mnemos --help` 为准。

## 项目结构

```text
mnemos/           后端 API、领域服务、存储、CLI、MCP 与异步任务
evaluation/       评测运行器、数据集、指标及 Mem0 对照
sdk/              Python SDK
frontend-admin/   管理后台（端口 3000）
frontend-chat/    对话界面（端口 3001）
tests/            单元、集成与 MCP 契约测试
scripts/          运维及评测入口
docs/             使用、开发、设计和评测文档
```

两个前端是独立的 Vite 项目，各自使用 `package-lock.json`。详见[管理后台](frontend-admin/README.md)与[对话界面](frontend-chat/README.md)。后端使用 Python 3.11+、FastAPI、PostgreSQL/pgvector、Redis 和 Celery。

## 评测与论文

五用户、30 题的受控开发集已完成修复后评估与 AI 辅助裁决：四组新运行共 120 条回答，两组未受修改影响的历史回答复用共 60 条。数据和结论范围见[评测说明](docs/EVALUATION.md)。这批数据曾用于开发，未实施独立人工评审；结果不证明系统在所有场景或指标上优于对照。

## 文档与开发

[文档中心](docs/README.md)汇总部署、架构、记忆规则、治理和评测入口。[开发指南](docs/DEVELOPMENT.md)说明隔离测试与前端构建方式。[更新日志](CHANGELOG.md)记录版本变更。

当前版本为 `v0.1.0-beta`，定位为毕业设计验证版。项目采用 [MIT License](LICENSE)。
