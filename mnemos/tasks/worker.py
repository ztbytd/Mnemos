"""Celery Worker 配置

本模块定义 Celery 应用和配置。
"""

from celery import Celery

from mnemos.config.settings import settings

# 创建 Celery 应用
celery_app = Celery(
    "mnemos",
    broker=settings.celery_broker_url_str,
    backend=settings.celery_result_backend_str,
    include=["mnemos.tasks.extraction"],
)

# Celery 配置
celery_app.conf.update(
    # 任务配置
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,

    # 结果配置
    result_expires=3600,  # 结果保留 1 小时
    result_backend_transport_options={
        "visibility_timeout": 3600,
    },

    # Worker 配置
    worker_prefetch_multiplier=1,  # 每次只取一个任务,保证顺序执行
    worker_max_tasks_per_child=1000,  # 每个 worker 进程最多处理 1000 个任务后重启

    # 任务路由配置
    task_routes={
        "mnemos.tasks.extraction.extract_memory_task": {
            "queue": "extraction",
        },
        "mnemos.tasks.extraction.recover_extraction_tasks": {
            "queue": "extraction-recovery",
        },
    },

    # Beat 只负责定期触发补偿扫描，真正扫描由独立 recovery worker 执行。
    beat_schedule={
        "recover-undispatched-extractions": {
            "task": "mnemos.tasks.extraction.recover_extraction_tasks",
            "schedule": settings.extraction_recovery_interval_seconds,
        },
    },

    # 重试配置
    task_acks_late=True,  # 任务执行完成后才确认
    task_reject_on_worker_lost=True,  # Worker 丢失时拒绝任务
)
