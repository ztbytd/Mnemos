# Mnemos MCP Server

MCP 接口把 Mnemos 的写入、召回、来源查询、反馈和健康检查提供给支持 MCP 的客户端。先按[使用与部署](../../docs/GETTING_STARTED.md)启动 API，并在管理端取得租户接入密钥。

安装本仓库 Python 包后，用 `mnemos-mcp install --help` 查看当前参数。安装命令要求租户接入密钥；建议明确指定 API 地址、租户 ID、用户 ID 和 Agent ID，例如：

```bash
mnemos-mcp install --api-url http://localhost:8000 --tenant-id demo --user-id alice --agent-id my-agent --api-key "YOUR_TENANT_KEY"
```

安装会写入本机 Claude Desktop 的 MCP 配置；重启客户端后可使用 `mnemos-mcp validate` 和 `mnemos-mcp test` 检查配置与连接。其他命令见 `mnemos-mcp --help`。接入密钥属于该租户，请勿把共享密钥交给互不信任的终端用户。

MCP 工具：`mnemos_write`、`mnemos_recall`、`mnemos_get_evidence`、`mnemos_report_feedback`、`mnemos_health`。写入后的抽取由 Worker 异步完成，召回前应确认任务已经结束。
