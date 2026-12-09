"""写入服务 - 负责处理原始事件的写入和触发抽取流程

本模块实现:
- L0 原样写入
- 幂等性保证 (基于 event_id)
- 多租户隔离
- 触发异步抽取流程
"""

from typing import Any, Dict, Optional
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.core.ingestion.classifier import ExtractionClassifier
from mnemos.storage.models import RawEvent
from mnemos.storage.repositories.extraction_queue import ExtractionQueueRepository
from mnemos.storage.repositories.raw_events import RawEventRepository


class IngestionService:
    """写入服务

    负责:
    1. 原样写入事件到 L0 层
    2. 判断是否需要抽取
    3. 将需要抽取的事件加入队列
    """

    def __init__(
        self,
        session: Session | AsyncSession,
        classifier: Optional[ExtractionClassifier] = None,
    ):
        """初始化写入服务

        Args:
            session: 数据库会话
            classifier: 分类器实例 (可选,默认创建新实例)
        """
        self.session = session
        self.raw_event_repo = RawEventRepository(session)
        self.extraction_queue_repo = ExtractionQueueRepository(session)
        self.classifier = classifier or ExtractionClassifier()
        self.is_async = isinstance(session, AsyncSession)

    async def write_raw_event_async(
        self,
        tenant_id: str,
        user_id: str,
        event_type: str,
        content: Dict[str, Any],
        agent_id: str = "default",
        event_id: Optional[UUID] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[RawEvent, bool]:
        """异步写入原始事件

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            event_type: 事件类型 (message, action, system)
            content: 事件内容
            event_id: 事件 ID (可选,自动生成)
            session_id: 会话 ID (可选)
            metadata: 元数据 (可选)

        Returns:
            tuple[RawEvent, bool]: (事件对象, 是否已加入抽取队列)

        Raises:
            ValueError: 参数验证失败
        """
        # 参数验证
        self._validate_params(tenant_id, user_id, event_type, content)

        # 生成或使用提供的 event_id
        if event_id is None:
            event_id = uuid4()

        # 写入 L0 原样层 (幂等性保证)
        event = await self.raw_event_repo.create_async(
            event_id=event_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            event_type=event_type,
            content=content,
            session_id=session_id,
            metadata=metadata,
        )

        # 判断是否需要抽取
        should_extract = self.classifier.should_extract(event)

        extraction_queued = False
        if should_extract:
            # 幂等重放不能产生第二条抽取任务。
            existing_task = await self.extraction_queue_repo.get_by_event_id_async(
                event_id
            )
            if existing_task is None:
                await self.extraction_queue_repo.enqueue_async(
                    event_id=event_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
            extraction_queued = True

        return event, extraction_queued

    def write_raw_event(
        self,
        tenant_id: str,
        user_id: str,
        event_type: str,
        content: Dict[str, Any],
        agent_id: str = "default",
        event_id: Optional[UUID] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[RawEvent, bool]:
        """同步写入原始事件

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            event_type: 事件类型 (message, action, system)
            content: 事件内容
            event_id: 事件 ID (可选,自动生成)
            session_id: 会话 ID (可选)
            metadata: 元数据 (可选)

        Returns:
            tuple[RawEvent, bool]: (事件对象, 是否已加入抽取队列)

        Raises:
            ValueError: 参数验证失败
        """
        # 参数验证
        self._validate_params(tenant_id, user_id, event_type, content)

        # 生成或使用提供的 event_id
        if event_id is None:
            event_id = uuid4()

        # 写入 L0 原样层 (幂等性保证)
        event = self.raw_event_repo.create(
            event_id=event_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            event_type=event_type,
            content=content,
            session_id=session_id,
            metadata=metadata,
        )

        # 判断是否需要抽取
        should_extract = self.classifier.should_extract(event)

        extraction_queued = False
        if should_extract:
            # 幂等重放不能产生第二条抽取任务。
            existing_task = self.extraction_queue_repo.get_by_event_id(event_id)
            if existing_task is None:
                self.extraction_queue_repo.enqueue(
                    event_id=event_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
            extraction_queued = True

        return event, extraction_queued

    def _validate_params(
        self,
        tenant_id: str,
        user_id: str,
        event_type: str,
        content: Dict[str, Any],
    ) -> None:
        """验证输入参数

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            event_type: 事件类型
            content: 事件内容

        Raises:
            ValueError: 参数验证失败
        """
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id 不能为空")

        if not user_id or not user_id.strip():
            raise ValueError("user_id 不能为空")

        valid_event_types = {"message", "action", "system"}
        if event_type not in valid_event_types:
            raise ValueError(
                f"event_type 必须是以下之一: {valid_event_types}, 得到: {event_type}"
            )

        if not content:
            raise ValueError("content 不能为空")

        if not isinstance(content, dict):
            raise ValueError("content 必须是字典类型")
