"""集成测试 - 数据库迁移验证

此测试验证数据库迁移是否正确创建了所有表和索引。
需要真实的 PostgreSQL 数据库连接。
"""

import pytest
from sqlalchemy import inspect, text


@pytest.mark.integration
class TestDatabaseMigration:
    """数据库迁移集成测试"""

    def test_all_tables_created(self, migrated_db_engine):
        """测试所有表是否创建成功"""
        inspector = inspect(migrated_db_engine)
        tables = inspector.get_table_names()

        expected_tables = [
            "raw_events",
            "structured_memories",
            "vector_memories",
            "extraction_queue",
        ]

        for table in expected_tables:
            assert table in tables, f"表 {table} 未创建"

    def test_raw_events_schema(self, migrated_db_engine):
        """测试 raw_events 表结构"""
        inspector = inspect(migrated_db_engine)
        columns = {col["name"]: col for col in inspector.get_columns("raw_events")}

        # 验证必要的列存在
        assert "id" in columns
        assert "event_id" in columns
        assert "tenant_id" in columns
        assert "user_id" in columns
        assert "agent_id" in columns
        assert "event_type" in columns
        assert "content" in columns
        assert "created_at" in columns

        # 验证索引
        indexes = inspector.get_indexes("raw_events")
        index_names = [idx["name"] for idx in indexes]

        assert "idx_raw_events_tenant_user" in index_names
        assert "idx_raw_events_agent" in index_names
        assert "idx_raw_events_created" in index_names

    def test_structured_memories_schema(self, migrated_db_engine):
        """测试 structured_memories 表结构"""
        inspector = inspect(migrated_db_engine)
        columns = {col["name"]: col for col in inspector.get_columns("structured_memories")}

        # 验证必要的列存在
        assert "id" in columns
        assert "memory_id" in columns
        assert "tenant_id" in columns
        assert "user_id" in columns
        assert "agent_id" in columns
        assert "memory_type" in columns
        assert "content" in columns
        assert "valid_from" in columns
        assert "valid_to" in columns
        assert "supersedes_id" in columns
        assert "superseded_by_id" in columns
        assert "source_event_ids" in columns
        assert "confidence" in columns
        assert "recall_weight" in columns
        assert "recall_count" in columns
        assert "assertion_status" in columns
        assert "event_time_from" in columns
        assert "event_time_to" in columns
        assert columns["fact_time_scope"]["nullable"] is True

        indexes = inspector.get_indexes("structured_memories")
        index_names = [idx["name"] for idx in indexes]
        assert "idx_structured_agent" in index_names

        # 验证外键
        foreign_keys = inspector.get_foreign_keys("structured_memories")
        assert len(foreign_keys) >= 2  # supersedes_id 和 superseded_by_id

    def test_vector_memories_schema(self, migrated_db_engine):
        """测试 vector_memories 表结构"""
        inspector = inspect(migrated_db_engine)
        columns = {col["name"]: col for col in inspector.get_columns("vector_memories")}

        # 验证必要的列存在
        assert "id" in columns
        assert "memory_id" in columns
        assert "tenant_id" in columns
        assert "user_id" in columns
        assert "embedding" in columns

        # 验证外键
        foreign_keys = inspector.get_foreign_keys("vector_memories")
        assert len(foreign_keys) >= 1  # memory_id 外键

    def test_extraction_queue_schema(self, migrated_db_engine):
        """测试 extraction_queue 表结构"""
        inspector = inspect(migrated_db_engine)
        columns = {col["name"]: col for col in inspector.get_columns("extraction_queue")}

        # 验证必要的列存在
        assert "id" in columns
        assert "event_id" in columns
        assert "tenant_id" in columns
        assert "user_id" in columns
        assert "status" in columns
        assert "priority" in columns
        assert "retry_count" in columns
        assert "max_retries" in columns
        assert "error_message" in columns
        assert "last_dispatched_at" in columns
        assert "dispatch_count" in columns
        assert "queue_wait_ms" in columns
        assert "processing_ms" in columns
        assert "extraction_llm_ms" in columns
        assert "conflict_detection_ms" in columns
        assert "embedding_ms" in columns
        assert "embedding_request_count" in columns
        assert "embedding_text_count" in columns

    def test_request_metrics_stage_schema(self, migrated_db_engine):
        """测试路由级阈值与请求阶段字段。"""
        inspector = inspect(migrated_db_engine)
        columns = {
            col["name"]: col for col in inspector.get_columns("request_metrics")
        }

        assert "route_class" in columns
        assert "warning_threshold_ms" in columns
        assert "critical_threshold_ms" in columns
        assert "recall_ms" in columns
        assert "chat_llm_ms" in columns
        assert "ttft_ms" in columns
        assert "l0_write_ms" in columns
        assert "embedding_ms" in columns
        assert "embedding_request_count" in columns
        assert "embedding_text_count" in columns

    def test_pgvector_extension(self, migrated_db_engine):
        """测试 pgvector 扩展是否安装"""
        with migrated_db_engine.connect() as conn:
            result = conn.execute(
                text("SELECT * FROM pg_extension WHERE extname = 'vector'")
            )
            extensions = result.fetchall()

            assert len(extensions) > 0, "pgvector 扩展未安装"

    def test_vector_index_exists(self, migrated_db_engine):
        """测试向量索引是否创建"""
        inspector = inspect(migrated_db_engine)
        indexes = inspector.get_indexes("vector_memories")
        index_names = [idx["name"] for idx in indexes]

        # 验证 HNSW 索引存在
        assert "idx_vector_embedding" in index_names
