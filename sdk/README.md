# Mnemos SDK

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Mnemos 记忆系统的 Python SDK，让你用三行代码轻松集成 AI 长期记忆能力。

## 特性

- **简洁易用**: 三行代码即可完成基本使用
- **同步/异步双模式**: 支持同步和异步两种使用方式
- **自动重试**: 内置指数退避重试机制，提高可靠性
- **类型安全**: 完整的类型注解，IDE 自动补全友好
- **友好的错误处理**: 清晰的异常信息，方便调试

## 安装

```bash
pip install mnemos-sdk
```

## 快速开始

### 三行代码示例

```python
from mnemos_sdk import MnemosClient

# 1. 创建客户端
client = MnemosClient(base_url="http://localhost:8000")

# 2. 写入记忆
client.write(
    tenant_id="myapp",
    user_id="user123",
    content={"role": "user", "text": "我喜欢吃苹果"}
)

# 3. 召回记忆
memories = client.recall(
    tenant_id="myapp",
    user_id="user123",
    query="用户喜欢什么水果？"
)

for memory in memories.memories:
    print(f"{memory.content} (置信度: {memory.confidence})")
```

### 完整示例

```python
from mnemos_sdk import MnemosClient

# 创建客户端（支持自定义配置）
client = MnemosClient(
    base_url="http://localhost:8000",
    timeout=30.0,
    max_retries=3
)

# 写入多条事件
events = [
    "我最喜欢的水果是苹果",
    "我对香蕉过敏",
    "我每天早上8点吃早餐",
]

for text in events:
    response = client.write(
        tenant_id="myapp",
        user_id="user123",
        content={"role": "user", "text": text},
        session_id="session_001"
    )
    print(f"✓ 写入成功: {response.event_id}")

# 召回相关记忆
recall_response = client.recall(
    tenant_id="myapp",
    user_id="user123",
    query="用户的饮食偏好是什么？",
    limit=10,
    min_confidence=0.7
)

print(f"\n召回到 {recall_response.total} 条记忆:")
for memory in recall_response.memories:
    print(f"- {memory.content}")
    print(f"  类型: {memory.memory_type}, 置信度: {memory.confidence:.2f}")
    print(f"  有效期: {memory.valid_period.from_time} ~ {memory.valid_period.to_time}")
```

### 异步模式

```python
import asyncio
from mnemos_sdk import MnemosClient

async def main():
    # 使用 async with 自动管理连接
    async with MnemosClient(base_url="http://localhost:8000") as client:
        # 异步写入
        await client.awrite(
            tenant_id="myapp",
            user_id="user123",
            content={"role": "user", "text": "我喜欢吃苹果"}
        )
        
        # 异步召回
        memories = await client.arecall(
            tenant_id="myapp",
            user_id="user123",
            query="用户喜欢什么？"
        )
        
        for memory in memories.memories:
            print(memory.content)

asyncio.run(main())
```

## API 文档

### MnemosClient

主客户端类，提供记忆系统的核心功能。

#### 初始化

```python
client = MnemosClient(
    base_url: str = "http://localhost:8000",  # API 服务地址
    api_key: str | None = None,                # API 密钥（可选）
    timeout: float = 30.0,                     # 请求超时时间（秒）
    max_retries: int = 3,                      # 最大重试次数
)
```

#### write() - 写入事件

将新事件写入记忆系统，触发后台抽取流程。

```python
response = client.write(
    tenant_id: str,                    # 租户 ID（必填）
    user_id: str,                      # 用户 ID（必填）
    content: dict,                     # 事件内容（必填）
    event_id: str | None = None,       # 事件 ID（可选，用于幂等）
    session_id: str | None = None,     # 会话 ID（可选）
    event_type: str = "message",       # 事件类型: message/action/system
    metadata: dict | None = None,      # 元数据（可选）
) -> WriteResponse
```

**返回值**: `WriteResponse`
- `event_id`: 事件唯一标识
- `status`: 状态（accepted）
- `extraction_queued`: 是否已进入抽取队列

#### recall() - 召回记忆

根据查询召回相关记忆，返回带证据链的结果。

```python
response = client.recall(
    tenant_id: str,                    # 租户 ID（必填）
    user_id: str,                      # 用户 ID（必填）
    query: str,                        # 查询文本（必填）
    intent: str | None = None,         # 意图类型: chat/task/review（可选）
    limit: int = 10,                   # 返回结果数量上限
    min_confidence: float = 0.5,       # 最低置信度阈值
    time_range: dict | None = None,    # 时间范围（可选）
) -> RecallResponse
```

**返回值**: `RecallResponse`
- `memories`: 记忆列表（`List[Memory]`）
- `total`: 召回总数
- `retrieval_strategy`: 使用的召回策略

#### health() - 健康检查

检查服务健康状态。

```python
status = client.health()  # -> dict
```

### 异步 API

所有同步方法都有对应的异步版本，方法名前加 `a` 前缀：

- `awrite()` - 异步写入
- `arecall()` - 异步召回
- `ahealth()` - 异步健康检查

## 异常处理

SDK 提供了清晰的异常层次结构，方便错误处理：

```python
from mnemos_sdk import (
    MnemosError,              # 基础异常
    MnemosConnectionError,    # 连接失败
    MnemosAPIError,           # API 错误
    MnemosValidationError,    # 输入验证错误
    MnemosTimeoutError,       # 请求超时
)

try:
    client.write(tenant_id="test", user_id="user1", content={})
except MnemosValidationError as e:
    print(f"输入验证失败: {e}")
except MnemosConnectionError as e:
    print(f"连接失败: {e}")
except MnemosTimeoutError as e:
    print(f"请求超时: {e}")
except MnemosAPIError as e:
    print(f"API 错误 ({e.status_code}): {e}")
except MnemosError as e:
    print(f"其他错误: {e}")
```

## 进阶用法

### 自定义重试策略

SDK 默认使用 `tenacity` 进行自动重试，你可以通过修改 `max_retries` 参数控制重试次数：

```python
# 禁用重试
client = MnemosClient(base_url="...", max_retries=1)

# 增加重试次数
client = MnemosClient(base_url="...", max_retries=5)
```

### 使用 API 密钥

```python
client = MnemosClient(
    base_url="https://api.mnemos.dev",
    api_key="your-api-key-here"
)
```

### 指定时间范围召回

```python
from datetime import datetime, timedelta

# 召回最近 7 天的记忆
time_range = {
    "start": (datetime.now() - timedelta(days=7)).isoformat(),
    "end": datetime.now().isoformat()
}

memories = client.recall(
    tenant_id="myapp",
    user_id="user123",
    query="最近发生了什么？",
    time_range=time_range
)
```

### 批量操作

```python
import asyncio
from mnemos_sdk import MnemosClient

async def batch_write(client, events):
    """批量异步写入"""
    tasks = [
        client.awrite(
            tenant_id="myapp",
            user_id=event["user_id"],
            content=event["content"]
        )
        for event in events
    ]
    return await asyncio.gather(*tasks)

async def main():
    async with MnemosClient() as client:
        events = [
            {"user_id": "user1", "content": {"text": "我喜欢苹果"}},
            {"user_id": "user2", "content": {"text": "我喜欢香蕉"}},
            {"user_id": "user3", "content": {"text": "我喜欢橙子"}},
        ]
        results = await batch_write(client, events)
        print(f"批量写入完成: {len(results)} 条")

asyncio.run(main())
```

## 最佳实践

### 1. 使用上下文管理器

推荐使用 `with` 语句自动管理连接：

```python
# 同步模式
with MnemosClient(base_url="...") as client:
    client.write(...)
    
# 异步模式
async with MnemosClient(base_url="...") as client:
    await client.awrite(...)
```

### 2. 合理设置置信度阈值

根据业务场景调整 `min_confidence`：

- **高精度场景**（如金融、医疗）: 0.8+
- **一般场景**（如聊天、推荐）: 0.5-0.7
- **召回优先场景**（如搜索）: 0.3-0.5

### 3. 使用幂等键避免重复写入

```python
import uuid

# 为每条消息生成唯一 ID
event_id = str(uuid.uuid4())

client.write(
    tenant_id="myapp",
    user_id="user123",
    event_id=event_id,  # 幂等键
    content={"text": "重要消息"}
)
```

### 4. 异常处理最佳实践

```python
from mnemos_sdk import MnemosClient, MnemosError
import logging

logger = logging.getLogger(__name__)

def safe_write(client, tenant_id, user_id, content):
    """带错误处理的写入"""
    try:
        return client.write(
            tenant_id=tenant_id,
            user_id=user_id,
            content=content
        )
    except MnemosError as e:
        logger.error(f"写入失败: {e}")
        # 可以选择重试或降级处理
        return None
```

## 性能建议

- **批量操作**: 使用异步模式 + `asyncio.gather()` 提高吞吐
- **连接复用**: 长期运行的应用应复用同一个 `MnemosClient` 实例
- **超时设置**: 根据网络环境调整 `timeout` 参数
- **分页查询**: 对于大量数据，使用 `limit` 参数分页获取

## 环境变量配置

SDK 支持通过环境变量配置默认参数：

```bash
export MNEMOS_BASE_URL="http://localhost:8000"
export MNEMOS_API_KEY="your-api-key"
export MNEMOS_TIMEOUT="30.0"
```

```python
import os
from mnemos_sdk import MnemosClient

client = MnemosClient(
    base_url=os.getenv("MNEMOS_BASE_URL", "http://localhost:8000"),
    api_key=os.getenv("MNEMOS_API_KEY"),
    timeout=float(os.getenv("MNEMOS_TIMEOUT", "30.0"))
)
```

## 开发与测试

### 安装开发依赖

```bash
pip install -e ".[dev]"
```

### 运行测试

```bash
# 运行所有测试
pytest

# 仅运行单元测试
pytest -m unit

# 运行集成测试（需要启动 API 服务）
pytest -m integration

# 生成覆盖率报告
pytest --cov=mnemos_sdk --cov-report=html
```

### 代码格式化

```bash
# 格式化代码
ruff format .

# 检查代码质量
ruff check .

# 类型检查
mypy mnemos_sdk
```

## 常见问题

### Q: SDK 支持哪些 Python 版本？

A: Python 3.11 及以上版本。

### Q: 如何调试 API 请求？

A: 可以启用 httpx 的日志：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Q: 支持自定义 HTTP 客户端配置吗？

A: 支持，可以通过 `kwargs` 传递给 `httpx.Client`：

```python
client = MnemosClient(
    base_url="...",
    verify=False,  # 禁用 SSL 验证（仅用于开发）
    proxies={"http://": "http://proxy:8080"}
)
```

### Q: 如何处理大量并发写入？

A: 使用异步模式 + 限流：

```python
import asyncio
from asyncio import Semaphore

async def rate_limited_write(client, semaphore, **kwargs):
    async with semaphore:
        return await client.awrite(**kwargs)

async def main():
    async with MnemosClient() as client:
        # 限制并发数为 10
        semaphore = Semaphore(10)
        tasks = [
            rate_limited_write(client, semaphore, ...)
            for _ in range(100)
        ]
        await asyncio.gather(*tasks)
```

## 版本历史

查看 [CHANGELOG.md](./CHANGELOG.md) 了解详细的版本更新记录。

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 链接

- [项目主页](https://github.com/mnemos/mnemos)
- [完整文档](https://mnemos.readthedocs.io)
- [API 文档](https://mnemos.readthedocs.io/api)
- [问题反馈](https://github.com/mnemos/mnemos/issues)
