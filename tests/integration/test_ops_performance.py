"""Integration coverage for operations-stage aggregation."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from mnemos.api.routes.ops import get_operations_overview
from mnemos.storage.models import ExtractionQueue, OperationAlert, RequestMetric, Tenant


@pytest.mark.asyncio
async def test_operations_overview_aggregates_request_and_extraction_stages(
    async_db_session,
) -> None:
    now = datetime.now(timezone.utc)

    session = async_db_session
    session.add(
        RequestMetric(
            tenant_id="tenant-a",
            method="POST",
            path="/api/v1/chat/stream",
            status_code=200,
            latency_ms=9000,
            route_class="chat_stream",
            warning_threshold_ms=3000,
            recall_ms=120,
            chat_llm_ms=8000,
            ttft_ms=950,
            l0_write_ms=40,
            embedding_ms=80,
            embedding_request_count=1,
            embedding_text_count=1,
        )
    )
    session.add(
        ExtractionQueue(
            event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
            status="completed",
            completed_at=now,
            queue_wait_ms=150,
            processing_ms=5000,
            extraction_llm_ms=4000,
            conflict_detection_ms=20,
            embedding_ms=600,
            embedding_request_count=1,
            embedding_text_count=4,
        )
    )
    await session.commit()

    overview = await get_operations_overview(alert_limit=10, db=session)

    stages = {stage.key: stage for stage in overview.latency_stages}
    assert stages["chat_ttft"].average_ms == 950
    assert stages["extraction_llm"].p95_ms == 4000
    assert stages["queue_wait"].sample_count == 1
    assert overview.embedding_request_count == 2
    assert overview.embedding_text_count == 5


@pytest.mark.asyncio
async def test_operations_overview_resolves_alert_tenant_names(async_db_session) -> None:
    session = async_db_session
    tenant_id = f"ops-named-{uuid4().hex}"
    missing_tenant_id = f"ops-missing-{uuid4().hex}"
    session.add(
        Tenant(
            tenant_id=tenant_id,
            name="浏览器验收租户",
            api_key=f"ops-key-{uuid4().hex}",
            status="disabled",
        )
    )
    session.add_all(
        [
            OperationAlert(
                severity="warning",
                alert_type="slow_ttft",
                message="named tenant alert",
                tenant_id=tenant_id,
            ),
            OperationAlert(
                severity="warning",
                alert_type="slow_ttft",
                message="missing tenant alert",
                tenant_id=missing_tenant_id,
            ),
        ]
    )
    await session.commit()

    overview = await get_operations_overview(alert_limit=50, db=session)
    alerts = {alert.message: alert for alert in overview.alerts}
    assert alerts["named tenant alert"].tenant_name == "浏览器验收租户"
    assert alerts["missing tenant alert"].tenant_name is None
