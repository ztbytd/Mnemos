"""快速开始示例 - 三行代码集成"""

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

print(f"召回到 {memories.total} 条记忆:")
for memory in memories.memories:
    print(f"- {memory.content} (置信度: {memory.confidence:.2f})")
