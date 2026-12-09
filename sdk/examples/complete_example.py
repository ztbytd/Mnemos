"""完整示例 - 用户偏好管理"""

from mnemos_sdk import MnemosClient

# 创建客户端
client = MnemosClient(
    base_url="http://localhost:8000",
    timeout=30.0,
    max_retries=3
)

print("=== Mnemos SDK 完整示例 ===\n")

# 模拟用户对话场景
print("1. 写入用户对话:")
conversations = [
    "我最喜欢的水果是苹果，尤其是红富士",
    "我对海鲜过敏，特别是虾和螃蟹",
    "我每天早上8点吃早餐，通常是燕麦粥",
    "我的生日是1990年5月15日",
    "我住在北京朝阳区",
    "我是一名软件工程师，专注于AI领域",
    "我喜欢在周末去爬山或者看电影",
]

session_id = "session_001"
for i, text in enumerate(conversations, 1):
    response = client.write(
        tenant_id="demo_app",
        user_id="alice",
        content={"role": "user", "text": text},
        session_id=session_id,
        metadata={"sequence": i}
    )
    print(f"  [{i}] ✓ {text[:30]}... (event_id: {response.event_id[:8]}...)")

print("\n等待记忆抽取完成...")
import time
time.sleep(3)  # 在实际应用中，可以通过 webhook 或轮询来确认

# 测试不同类型的查询
print("\n2. 召回测试:")

queries = [
    ("用户喜欢什么水果？", "preference"),
    ("用户有什么过敏源？", "fact"),
    ("用户的早餐习惯是什么？", "event"),
    ("用户的职业是什么？", "profile"),
    ("用户住在哪里？", "fact"),
]

for query, expected_type in queries:
    print(f"\n查询: {query}")

    response = client.recall(
        tenant_id="demo_app",
        user_id="alice",
        query=query,
        limit=5,
        min_confidence=0.5
    )

    print(f"  召回策略: {response.retrieval_strategy}")
    print(f"  结果数量: {response.total}")

    if response.memories:
        for i, memory in enumerate(response.memories[:3], 1):
            print(f"  [{i}] {memory.content}")
            print(f"      类型: {memory.memory_type}, 置信度: {memory.confidence:.2f}")
            print(f"      有效期: {memory.valid_period.from_time.strftime('%Y-%m-%d %H:%M')}")
            print(f"      来源事件: {len(memory.source_ref.event_ids)} 个")
    else:
        print("  (未找到相关记忆)")

# 测试时间范围过滤
print("\n3. 时间范围召回:")
from datetime import datetime, timedelta

time_range = {
    "start": (datetime.now() - timedelta(hours=1)).isoformat(),
    "end": datetime.now().isoformat()
}

response = client.recall(
    tenant_id="demo_app",
    user_id="alice",
    query="最近的对话内容",
    time_range=time_range,
    limit=10
)

print(f"  最近 1 小时内的记忆: {response.total} 条")

# 健康检查
print("\n4. 服务健康检查:")
health = client.health()
print(f"  状态: {health}")

print("\n=== 示例完成 ===")
