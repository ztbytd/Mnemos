"""评测接口 - /api/v1/eval/*

把基础评估运行器 (evaluation 包) 暴露为 HTTP, 供前端"系统评估"面板:
- POST /eval/runs        触发一次评测 (后台异步执行, 立即返回 run_id)
- GET  /eval/runs        列出评测运行记录
- GET  /eval/runs/{id}   查询单次评测结果 (EvaluationMetrics.to_dict, 前端零转换)
- GET  /eval/datasets    列出可用数据集

运行记录和完整结果持久化到 evaluation_runs；每次运行使用隔离租户命名空间。
"""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from evaluation.datasets.loader import DatasetLoader
from evaluation.runner import EvaluationRunner, recall_options_for_mode
from mnemos.core.ingestion.service import IngestionService
from mnemos.core.retrieval.service import RecallService
from mnemos.storage.database import AsyncSessionLocal
from mnemos.storage.models import EvaluationRun
from mnemos.api.dependencies import get_db_session, require_admin

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_admin)])

# evaluation/datasets 目录 (routes -> api -> mnemos -> 项目根)
DATASETS_DIR = Path(__file__).resolve().parents[3] / "evaluation" / "datasets"
# Serialize run admission across API processes using a transaction-scoped lock.
EVAL_ADMISSION_LOCK = 0x4D4E454D4F535F45


# ===== Models =====


class EvalRunRequest(BaseModel):
    """评测触发请求"""

    dataset: str = Field(..., description="evaluation/datasets 下的 JSON 数据集名")
    wait_after_write: float = Field(
        0.1, ge=0.0, le=10.0, description="写入后等待秒数 (等异步抽取)"
    )
    user_concurrency: int = Field(
        5, ge=1, le=5, strict=True, description="并行用户上限；同一用户严格按时间线执行"
    )
    mode: Literal[
        "full",
        "history_concat",
        "vector_only",
        "keyword_only",
        "no_intent",
        "no_temporal",
        "open_source",
    ] = Field("full", description="完整系统、单路基线或功能裁剪模式")


class EvalRunSummary(BaseModel):
    """运行记录摘要 (列表用)"""

    run_id: str
    dataset: str
    mode: str
    status: str  # running | completed | failed
    started_at: str
    finished_at: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


# ===== Helpers =====


def _load_dataset(name: str):
    """按名加载数据集"""
    if not isinstance(name, str) or not name.strip() or any(char in name for char in ("/", "\\", ":", "\0")):
        raise ValueError("数据集必须使用目录内的文件名，不能包含路径")
    filename = name if name.endswith(".json") else f"{name}.json"
    path = (DATASETS_DIR / filename).resolve()
    if path.parent != DATASETS_DIR.resolve():
        raise ValueError("数据集路径超出允许目录")
    if not path.exists():
        raise ValueError(f"数据集不存在: {name}")
    return DatasetLoader.load_from_json(path)


def _result_summary(result: dict) -> dict:
    summary = {
        "total_queries": result["summary"]["total_queries"],
        "f1_score": result["accuracy"]["f1_score"],
        "precision": result["accuracy"]["precision"],
        "recall": result["accuracy"]["recall"],
        "traceability_rate": result["governance"]["traceability_rate"],
        "invalid_memory_recall_rate": result["governance"]["invalid_memory_recall_rate"],
        "answer_keyword_accuracy": result["answer"]["keyword_accuracy"],
    }
    if "execution" in result:
        summary["execution"] = {key: result["execution"][key] for key in (
            "status", "partial", "expected_queries", "processed_queries",
            "remaining_queries", "committed_writes", "current_stage",
        )}
        summary["execution"].update({key: result["execution"][key] for key in (
            "user_concurrency", "effective_user_concurrency", "scheduling",
            "wall_time_ms", "baseline_operation_concurrency",
        ) if key in result["execution"]})
    return summary


async def _save_eval_checkpoint(run_id: str, result: dict) -> None:
    # A separate transaction must not commit an in-flight ingestion/savepoint.
    async with AsyncSessionLocal() as session:
        run = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        if run is None or run.status != "running":
            raise RuntimeError("评测检查点只能写入当前运行记录")
        run.result = result
        run.summary = _result_summary(result)
        await session.commit()


async def _run_eval(run_id: str, dataset_name: str, wait_after_write: float,
                    user_concurrency: int = 5) -> None:
    """后台执行评测 (自建 session, 因请求 session 已关闭)"""
    runner = None
    try:
        dataset = DatasetLoader.namespace_for_run(_load_dataset(dataset_name), run_id)
        async with AsyncSessionLocal() as session:
            run = await session.scalar(
                select(EvaluationRun).where(EvaluationRun.run_id == run_id)
            )
            if run is None:
                raise RuntimeError(f"评测运行记录不存在: {run_id}")
            mode = run.mode

        @asynccontextmanager
        async def runner_factory():
            # Each user owns its session, services, SDK collector and replay
            # state. Checkpoints use yet another short-lived transaction.
            async with AsyncSessionLocal() as session:
                yield EvaluationRunner(
                    IngestionService(session),
                    RecallService(session, **recall_options_for_mode(mode)),
                    mode=mode,
                )

        async with runner_factory() as runner:
            metrics = await runner.run_evaluation(
                dataset, wait_after_write=wait_after_write, verbose=False,
                checkpoint=lambda result: _save_eval_checkpoint(run_id, result),
                user_concurrency=user_concurrency, runner_factory=runner_factory,
            )
            result = runner.partial_result or metrics.to_dict()
        async with AsyncSessionLocal() as session:
            run = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
            if run is None:
                raise RuntimeError(f"评测运行记录不存在: {run_id}")
            run.status = "completed"
            run.finished_at = datetime.utcnow()
            run.result = result
            run.summary = _result_summary(result)
            await session.commit()
        logger.info(f"Eval run {run_id} completed")
    except (Exception, asyncio.CancelledError) as e:
        logger.error(f"Eval run {run_id} failed: {e}", exc_info=True)
        async with AsyncSessionLocal() as session:
            run = await session.scalar(
                select(EvaluationRun).where(EvaluationRun.run_id == run_id)
            )
            if run is not None:
                run.status = "failed"
                run.finished_at = datetime.utcnow()
                run.error = str(e) or type(e).__name__
                if runner is not None and runner.partial_result is not None:
                    # Includes responses/tokens from the failed stage, even if
                    # the last successful checkpoint preceded that stage.
                    result = dict(runner.partial_result)
                    if result["execution"]["status"] != "failed":
                        result["execution"] = {**result["execution"], "status": "failed", "partial": True,
                                               "current_stage": "finalization",
                                               "failure": {"type": type(e).__name__, "message": str(e)}}
                    run.result = result
                    run.summary = _result_summary(result)
                elif isinstance(run.result, dict) and "execution" in run.result:
                    result = dict(run.result)
                    result["execution"] = {**result["execution"], "status": "failed", "partial": True,
                                           "failure": {"type": type(e).__name__, "message": str(e)}}
                    run.result = result
                    run.summary = _result_summary(result)
                await session.commit()
        if isinstance(e, asyncio.CancelledError):
            raise


# ===== Endpoints =====


@router.post("/eval/runs", tags=["Evaluation"])
async def create_eval_run(
    request: EvalRunRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db_session),
) -> Dict[str, Any]:
    """触发一次评测 (后台异步执行)"""
    # 校验数据集存在 (提前失败, 避免后台才报错)
    try:
        _load_dataset(request.dataset)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": EVAL_ADMISSION_LOCK})
    active = await db.scalar(select(EvaluationRun.run_id).where(EvaluationRun.status == "running").limit(1))
    if active is not None:
        raise HTTPException(status_code=409, detail="已有评测运行中，请等待完成后再提交")

    run_id = str(uuid.uuid4())
    started_at = datetime.utcnow()
    db.add(
        EvaluationRun(
            run_id=run_id,
            dataset=request.dataset,
            mode=request.mode,
            status="running",
            started_at=started_at,
            summary={"execution": {
                "user_concurrency": request.user_concurrency,
                "scheduling": "per_user" if request.user_concurrency > 1 else "serial",
            }},
        )
    )
    await db.commit()
    background_tasks.add_task(
        _run_eval, run_id, request.dataset, request.wait_after_write, request.user_concurrency
    )
    return {
        "run_id": run_id,
        "status": "running",
        "started_at": started_at.isoformat(),
        "user_concurrency": request.user_concurrency,
    }


@router.get("/eval/runs", response_model=List[EvalRunSummary], tags=["Evaluation"])
async def list_eval_runs(
    db: AsyncSession = Depends(get_db_session),
) -> List[EvalRunSummary]:
    """列出评测运行记录 (按开始时间倒序, 不含大 result 体)"""
    runs = list(
        (
            await db.execute(
                select(EvaluationRun).order_by(EvaluationRun.started_at.desc())
            )
        ).scalars().all()
    )
    return [
        EvalRunSummary(
            run_id=r.run_id,
            dataset=r.dataset,
            mode=r.mode,
            status=r.status,
            started_at=r.started_at.isoformat(),
            finished_at=r.finished_at.isoformat() if r.finished_at else None,
            summary=r.summary,
            error=r.error,
        )
        for r in runs
    ]


@router.get("/eval/runs/{run_id}", tags=["Evaluation"])
async def get_eval_run(
    run_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> Dict[str, Any]:
    """查询单次评测完整结果"""
    run = await db.scalar(
        select(EvaluationRun).where(EvaluationRun.run_id == run_id)
    )
    if run is None:
        raise HTTPException(status_code=404, detail="评测运行记录不存在")
    return {
        "run_id": run.run_id,
        "dataset": run.dataset,
        "mode": run.mode,
        "status": run.status,
        "started_at": run.started_at.isoformat(),
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "result": run.result,
        "summary": run.summary,
        "error": run.error,
    }


@router.get("/eval/datasets", tags=["Evaluation"])
async def list_datasets() -> Dict[str, List[str]]:
    """列出可用数据集"""
    files = [p.stem for p in DATASETS_DIR.glob("*.json")] if DATASETS_DIR.exists() else []
    return {"datasets": sorted(files)}
