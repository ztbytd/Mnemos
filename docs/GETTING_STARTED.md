# 使用、部署与排障

本页对应仓库的单机 Docker Compose 环境。生产网络、身份绑定、备份恢复和负载能力需另行验收。开发测试见[开发指南](DEVELOPMENT.md)。

## 启动服务

1. 复制 `.env.example` 为 `.env`，设置 `ADMIN_API_KEY`、模型地址、模型名和密钥。不要提交 `.env`。
2. 运行 `docker compose up --build -d`，再用 `docker compose ps` 查看状态。
3. 检查 `http://localhost:8000/health`；管理端位于 `http://localhost:3000`，对话端位于 `http://localhost:3001`。

在仓库根目录运行以下命令。

```bash
cp .env.example .env
docker compose up --build -d
docker compose ps
curl http://localhost:8000/health
```

API 容器启动时执行数据库迁移；`postgres` 和 `redis` 提供存储与队列，`worker` 异步抽取记忆，`queue-recovery` 和 `scheduler` 补偿超时任务。写入成功后需等待抽取完成，才能检查跨会话召回。接口以运行中的 `http://localhost:8000/docs` 为准。

## 模型配置

回答、意图分类、抽取和向量分别由 `CHAT_*`、`INTENT_*`、`EXTRACTION_*`、`EMBEDDING_*` 配置。同一平台可分别填入相同地址与密钥；留空时沿用通用 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。`INTENT_MODEL` 留空时沿用 `EXTRACTION_MODEL`。如果只填某组 `BASE_URL` 而没有该组 `API_KEY`，该组暂用通用模型及平台，避免把通用密钥送往新地址。

从旧版“回答复用意图供应商”的配置升级时，把当前有效的 `INTENT_MODEL`、`INTENT_BASE_URL`、`INTENT_API_KEY` 复制到相应的 `CHAT_*`。更换向量模型或维度还需验证旧向量兼容性与重建方案。

可选的 Mem0 对照服务通过 `docker compose --profile baseline up -d --build mem0-baseline` 启动。它的模型调用使用 `EXTRACTION_*`，向量调用使用通用 `OPENAI_*`；当前受控评测配置分别指向 Aicentos 与 AIHubMix。代理按接口类型分别路由，正式评测预检还会核对运行容器中的提供方地址和凭证。实际评测与费用口径见[评测说明](EVALUATION.md)。

## 创建租户并验证写入

用 `.env` 中的 `ADMIN_API_KEY` 登录管理端，创建租户并保存接入密钥。CLI 示例中的占位符应替换为该租户的接入密钥：

```bash
pip install -e .
mnemos --tenant demo --api-key "<租户接入密钥>" write --user alice --content "我喜欢吃苹果"
mnemos --tenant demo --api-key "<租户接入密钥>" recall --user alice --query "我喜欢什么水果？"
```

也可使用 [MCP Server](../mnemos/mcp/README.md)、[Python SDK](../sdk/README.md) 或 HTTP API。CLI 参数以 `mnemos --help` 和各子命令的 `--help` 为准。不要把共享租户密钥直接发给互不信任的终端用户。

## 排查

```bash
docker compose ps
docker compose logs --tail=100 api worker queue-recovery scheduler
docker compose exec postgres pg_isready -U mnemos -d mnemos
docker compose exec redis redis-cli ping
```

| 现象 | 先检查 |
| --- | --- |
| API 启动失败 | PostgreSQL、Redis、`.env`、迁移与 `api` 日志 |
| 写入成功但召回为空 | Worker、队列恢复、抽取任务状态和异步处理时间 |
| 模型调用失败 | 对应角色的模型、地址、凭证；不要打印密钥 |
| 前端无法访问 | 前端容器、API 健康状态 |
| Windows `cmd.exe` 的评测输出路径报 `WinError 123` | 旧版脚本把单引号当路径字符；当前 `run_thesis_formal.py` 接受成对外层引号，`cmd.exe` 示例仍建议使用双引号 |

以上只验证服务运行；隔离、冲突治理和恢复能力要分别验收。
