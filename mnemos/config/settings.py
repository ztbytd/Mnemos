"""应用配置管理"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置类"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 数据库配置
    database_url: PostgresDsn = Field(
        default="postgresql://mnemos:mnemos_local_dev_only@localhost:5432/mnemos",
        description="数据库连接 URL",
    )
    database_pool_size: int = Field(default=10, ge=1, le=100)
    database_pool_timeout: int = Field(default=30, ge=1)
    database_pool_recycle: int = Field(default=3600, ge=60)

    # Redis 配置
    redis_url: RedisDsn = Field(
        default="redis://localhost:6379/0",
        description="Redis 连接 URL",
    )

    # Celery 配置
    celery_broker_url: RedisDsn = Field(
        default="redis://localhost:6379/0",
        description="Celery Broker URL",
    )
    celery_result_backend: RedisDsn = Field(
        default="redis://localhost:6379/1",
        description="Celery Result Backend URL",
    )
    extraction_recovery_interval_seconds: int = Field(
        default=30, ge=5, description="抽取队列补偿扫描间隔(秒)"
    )
    extraction_dispatch_timeout_seconds: int = Field(
        default=90, ge=30, description="pending 任务再次投递前的等待时间(秒)"
    )
    extraction_processing_timeout_seconds: int = Field(
        default=1800, ge=60, description="processing 任务判定失联的时间(秒)"
    )

    # LLM 配置
    openai_api_key: str = Field(default="", description="OpenAI API Key")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI API Base URL",
    )
    embedding_model: str = Field(
        default="text-embedding-3-large",
        description="Embedding 模型名称",
    )
    embedding_base_url: str = Field(
        default="", description="Embedding 专用 API Base URL；留空沿用通用地址"
    )
    embedding_api_key: str = Field(
        default="", description="Embedding 专用 API Key；留空沿用通用密钥"
    )
    embedding_dimensions: int = Field(
        default=3072,
        ge=1,
        description="Embedding 输出维度，必须与数据库向量字段一致",
    )
    extraction_model: str = Field(
        default="gpt-6-sol",
        description="抽取模型名称",
    )
    extraction_base_url: str = Field(
        default="", description="记忆抽取专用 API Base URL；留空沿用通用地址"
    )
    extraction_api_key: str = Field(
        default="", description="记忆抽取专用 API Key；留空沿用通用密钥"
    )
    intent_model: str = Field(
        default="",
        description="意图分类模型名称；留空时沿用抽取模型",
    )
    intent_base_url: str = Field(
        default="",
        description="意图分类 API Base URL；留空时沿用通用地址",
    )
    intent_api_key: str = Field(
        default="",
        description="意图分类 API Key；留空且未单独设置地址时沿用通用密钥",
    )
    extraction_reasoning_effort: str = Field(
        default="low",
        description="记忆抽取的推理强度",
    )
    extraction_context_limit: int = Field(
        default=100, ge=1,
        description="抽取时可提供给模型的当前有效记忆上限；超过时停止写入并报错",
    )
    chat_model: str = Field(
        default="gpt-5.6-luna",
        description="对话生成模型名称 (记忆增强对话代理使用)",
    )
    chat_base_url: str = Field(
        default="", description="回答模型专用 API Base URL；留空沿用通用地址"
    )
    chat_api_key: str = Field(
        default="", description="回答模型专用 API Key；留空沿用通用密钥"
    )
    chat_reasoning_effort: str = Field(
        default="low",
        description="对话生成的推理强度",
    )
    chat_token_counter: str = Field(
        default="conservative",
        description="证据文本计数方式: conservative, tiktoken, tokenizer_json",
    )
    chat_tokenizer_path: str = Field(
        default="", description="tokenizer_json 对应的 tokenizer.json 路径",
    )
    chat_tokenizer_model: str = Field(
        default="", description="tokenizer_json 精确绑定的回答模型名称",
    )
    chat_citation_repair_enabled: bool = Field(
        default=True,
        description="允许回答模型做一次缺引补标及必要的覆盖关系和语义初审",
    )
    chat_context_window_tokens: int | None = Field(
        default=None, ge=1024,
        description="回答模型实际上下文容量；未配置时回退到 TOKEN_BUDGET",
    )
    chat_response_reserve_tokens: int = Field(
        default=4096, ge=0,
        description="从模型上下文中为回答和请求框架预留的 token 数",
    )
    llm_timeout: int = Field(default=180, ge=1, description="LLM 请求超时时间(秒)")
    llm_max_retries: int = Field(default=3, ge=0, description="LLM 请求最大重试次数")
    eval_input_cost_per_million: float = Field(
        default=-1, description="评测生成模型输入价格；-1 表示未知"
    )
    eval_output_cost_per_million: float = Field(
        default=-1, description="评测生成模型输出价格；-1 表示未知"
    )
    eval_intent_input_cost_per_million: float = Field(
        default=-1, description="评测意图分类模型输入价格；-1 表示未知"
    )
    eval_intent_output_cost_per_million: float = Field(
        default=-1, description="评测意图分类模型输出价格；-1 表示未知"
    )
    eval_chat_input_cost_per_million: float = Field(
        default=-1, description="评测回答模型输入价格；-1 表示未知"
    )
    eval_chat_output_cost_per_million: float = Field(
        default=-1, description="评测回答模型输出价格；-1 表示未知"
    )
    eval_extraction_input_cost_per_million: float = Field(
        default=-1, description="评测抽取模型输入价格；-1 表示未知"
    )
    eval_extraction_output_cost_per_million: float = Field(
        default=-1, description="评测抽取模型输出价格；-1 表示未知"
    )
    eval_baseline_input_cost_per_million: float = Field(
        default=-1, description="评测 Mem0 模型输入价格；-1 表示未知"
    )
    eval_baseline_output_cost_per_million: float = Field(
        default=-1, description="评测 Mem0 模型输出价格；-1 表示未知"
    )
    eval_embedding_cost_per_million: float = Field(
        default=-1, description="评测向量模型价格；-1 表示未知"
    )
    eval_open_source_url: str = Field(
        default="", description="代表性开源记忆系统评测适配器地址"
    )
    eval_open_source_api_key: str = Field(
        default="", description="开源记忆系统评测适配器凭证"
    )
    eval_open_source_name: str = Field(
        default="", description="正式评测所用开源记忆系统名称"
    )
    eval_open_source_version: str = Field(
        default="", description="正式评测所用开源记忆系统版本或提交"
    )
    eval_open_source_timeout: int = Field(
        default=180,
        ge=1,
        description="外部开源基线单次写入或召回超时（秒）",
    )

    # 应用配置
    app_name: str = Field(default="Mnemos", description="应用名称")
    app_version: str = Field(default="0.1.0", description="应用版本")
    debug: bool = Field(
        default=False,
        validation_alias="MNEMOS_DEBUG",
        description="调试模式",
    )
    testing: bool = Field(default=False, description="测试模式")
    auth_enabled: bool = Field(default=True, description="启用接入方 API Key 认证")
    admin_api_key: str = Field(default="", description="运营管理端 API Key")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="日志级别",
    )
    cors_origins: list[str] = Field(
        default=[
            "http://localhost:3000",  # 运营后台 frontend-admin
            "http://localhost:3001",  # 对话助手 frontend-chat
            "http://localhost:8000",
        ],
        description="CORS 允许的源",
    )

    # API 配置
    api_rate_limit: str = Field(
        default="100/minute",
        pattern=r"^[1-9]\d*/(second|minute|hour|day)s?$",
        description="API 速率限制，例如 100/minute",
    )
    api_prefix: str = Field(default="/api/v1", description="API 路由前缀")
    ops_online_window_seconds: int = Field(default=300, ge=60, description="租户在线判定窗口(秒)")
    ops_slow_request_ms: int = Field(default=2000, ge=1, description="慢请求告警阈值(毫秒)")
    ops_chat_warning_ms: int = Field(
        default=15000,
        ge=1,
        description="非流式对话慢请求警告阈值(毫秒)",
    )
    ops_chat_critical_ms: int = Field(
        default=30000,
        ge=1,
        description="非流式对话慢请求严重告警阈值(毫秒)",
    )
    ops_stream_ttft_warning_ms: int = Field(
        default=5000,
        ge=1,
        description="流式对话首 token 延迟警告阈值(毫秒)",
    )
    ops_queue_pending_warning_seconds: int = Field(
        default=120,
        ge=30,
        description="最老 pending 抽取任务达到该时长后标记队列告警",
    )
    ops_queue_processing_warning_seconds: int = Field(
        default=1800,
        ge=60,
        description="最老 processing 抽取任务达到该时长后标记队列告警",
    )

    # 记忆系统配置
    extraction_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="分类器判断是否抽取的置信度阈值",
    )
    promotion_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="L1→L2 晋升的召回权重阈值",
    )
    min_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="召回时的最低置信度过滤",
    )
    max_recall_results: int = Field(
        default=50,
        ge=1,
        le=500,
        description="单次召回最大结果数",
    )
    evidence_selector_max_candidates: int = Field(
        default=10, ge=1, le=100,
        description="证据选择器接收的候选数量上限，不是回答证据的固定条数",
    )
    token_budget: int = Field(
        default=65536,
        ge=100,
        le=100000,
        description="回答证据的共同文本 token 预算上限；同时受模型剩余上下文约束",
    )
    conflict_similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="冲突检测的语义相似度阈值",
    )

    # 性能配置
    enable_query_cache: bool = Field(default=True, description="启用查询缓存")
    cache_ttl: int = Field(default=300, ge=0, description="缓存过期时间(秒)")
    vector_index_m: int = Field(
        default=16,
        ge=2,
        le=100,
        description="HNSW 索引参数 M",
    )
    vector_index_ef_construction: int = Field(
        default=64,
        ge=1,
        le=1000,
        description="HNSW 索引参数 ef_construction",
    )

    # 监控配置 (可选)
    sentry_dsn: str = Field(default="", description="Sentry DSN")
    prometheus_port: int = Field(default=9090, ge=1024, le=65535, description="Prometheus 端口")

    def model_provider(
        self, role: Literal["chat", "intent", "extraction", "embedding"]
    ) -> tuple[str, str, str]:
        """Return model, endpoint and key for one role without mixing provider credentials."""
        model = getattr(self, f"{role}_model") or self.extraction_model
        base_url = getattr(self, f"{role}_base_url")
        api_key = getattr(self, f"{role}_api_key")
        if base_url and not api_key:
            # A partially configured provider must never receive the shared key.
            fallback_model = (
                self.embedding_model if role == "embedding" else self.extraction_model
            )
            return fallback_model, self.openai_base_url, self.openai_api_key
        return model, base_url or self.openai_base_url, api_key or self.openai_api_key

    @property
    def database_url_str(self) -> str:
        """返回数据库 URL 字符串"""
        return str(self.database_url)

    @property
    def redis_url_str(self) -> str:
        """返回 Redis URL 字符串"""
        return str(self.redis_url)

    @property
    def celery_broker_url_str(self) -> str:
        """返回 Celery Broker URL 字符串"""
        return str(self.celery_broker_url)

    @property
    def celery_result_backend_str(self) -> str:
        """返回 Celery Result Backend URL 字符串"""
        return str(self.celery_result_backend)


@lru_cache
def get_settings() -> Settings:
    """获取配置单例"""
    return Settings()


# 导出配置实例
settings = get_settings()

