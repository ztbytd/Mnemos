# Mnemos Chat Client

Mnemos 端到端验收客户端，不是面向最终用户的通用聊天产品。

首个计划试运行的场景是受控访问者的跨会话记忆对话；范围、验收路径和身份限制见[评测说明](../docs/EVALUATION.md)。当前界面允许手动选择用户，API Key 只绑定接入租户，因此不能把共享租户凭证直接发给互不信任的终端用户。

- “对话验收”观察召回、Prompt 注入、流式回答和异步写回状态。
- “写入验收”只写入原始事件并观察记忆抽取结果。
- 默认自动绑定 `agent_id=frontend-chat` 和 UUID 会话；高级设置用于验证 Agent 隔离与跨会话记忆。

## 开发

```powershell
npm install
npm run dev
```

开发服务器运行在 `http://localhost:3001`，通过 Vite 代理访问后端 `http://localhost:8000`。

## 构建

```powershell
npm run build
```
