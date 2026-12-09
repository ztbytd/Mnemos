import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { extractErrorMessage } from "@/api/client";
import {
  useCorrectMemory,
  useFeedbacks,
  useInvalidate,
  useUpdateFeedback,
  type FeedbackFilters,
} from "@/api/hooks";
import type {
  FeedbackResponse,
  FeedbackStatus,
  FeedbackType,
} from "@/api/types";
import { EmptyState, Spinner, StatusPill } from "@/components/common";

const STATUS_LABELS: Record<FeedbackStatus, string> = {
  pending: "待处理",
  reviewed: "已复核",
  resolved: "已解决",
};

const TYPE_LABELS: Record<FeedbackType, string> = {
  incorrect: "内容不正确",
  outdated: "内容已过时",
  conflict: "存在冲突",
  correct: "确认正确",
};

function FeedbackStatusPill({ status }: { status: FeedbackStatus }) {
  const colors: Record<FeedbackStatus, string> = {
    pending: "bg-amber-100 text-amber-700",
    reviewed: "bg-blue-100 text-blue-700",
    resolved: "bg-emerald-100 text-emerald-700",
  };
  return (
    <span className={`rounded-full px-2.5 py-1 text-xs font-medium ${colors[status]}`}>
      {STATUS_LABELS[status]}
    </span>
  );
}

function ReviewCard({ feedback }: { feedback: FeedbackResponse }) {
  const [note, setNote] = useState(feedback.resolution_note ?? "");
  const [action, setAction] = useState<"confirm" | "correct" | "invalidate">(
    feedback.feedback_type === "correct" || feedback.memory_status === "invalid"
      ? "confirm"
      : "correct",
  );
  const [correctedContent, setCorrectedContent] = useState(feedback.memory_content);
  const update = useUpdateFeedback();
  const correct = useCorrectMemory();
  const invalidate = useInvalidate();

  useEffect(() => {
    setNote(feedback.resolution_note ?? "");
    setCorrectedContent(feedback.memory_content);
  }, [feedback.id, feedback.resolution_note]);

  function changeStatus(status: FeedbackStatus) {
    update.mutate({
      feedbackId: feedback.id,
      status,
      resolutionNote: note.trim() || undefined,
    });
  }

  function executeResolution() {
    const resolution = note.trim();
    if (!resolution) return;
    if (action === "correct") {
      correct.mutate({
        memoryIntId: feedback.memory_id,
        content: correctedContent.trim(),
        reason: resolution,
        feedbackId: feedback.id,
      });
      return;
    }
    if (action === "invalidate") {
      invalidate.mutate({
        memoryIntId: feedback.memory_id,
        reason: resolution,
        feedbackId: feedback.id,
      });
      return;
    }
    changeStatus("resolved");
  }

  const resolving = update.isPending || correct.isPending || invalidate.isPending;
  const resolutionSucceeded = update.isSuccess || correct.isSuccess || invalidate.isSuccess;
  const resolutionError = update.error ?? correct.error ?? invalidate.error;
  const canExecute =
    !!note.trim() &&
    !resolving &&
    (action !== "correct" ||
      (!!correctedContent.trim() && correctedContent.trim() !== feedback.memory_content.trim()));

  return (
    <article className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded bg-rose-50 px-2 py-1 text-xs font-medium text-rose-700">
              {TYPE_LABELS[feedback.feedback_type]}
            </span>
            <FeedbackStatusPill status={feedback.status} />
            <StatusPill status={feedback.memory_status} />
          </div>
          <p className="mt-2 text-xs text-slate-400">
            反馈 #{feedback.id} · {new Date(feedback.created_at).toLocaleString()}
          </p>
        </div>
        <Link
          to={`/tenants/${encodeURIComponent(feedback.tenant_id)}`}
          className="text-sm text-brand-600 hover:text-brand-700 hover:underline"
        >
          查看租户记忆 →
        </Link>
      </div>

      <div className="mt-4 rounded-lg border border-slate-100 bg-slate-50 p-4">
        <div className="text-xs text-slate-400">
          {feedback.tenant_id} / {feedback.user_id} · 记忆 #{feedback.memory_id}
        </div>
        <p className={`mt-2 text-sm ${feedback.memory_status === "invalid" ? "text-slate-400 line-through" : "text-slate-800"}`}>
          {feedback.memory_content}
        </p>
      </div>

      <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
        <div>
          <dt className="text-xs text-slate-400">反馈说明</dt>
          <dd className="mt-1 text-slate-700">{feedback.comment || "未填写"}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-400">报告者</dt>
          <dd className="mt-1 text-slate-700">{feedback.reporter || "匿名"}</dd>
        </div>
      </dl>

      <div className="mt-4">
        <label className="text-xs font-medium text-slate-600" htmlFor={`resolution-${feedback.id}`}>
          复核结论 / 处理备注
        </label>
        <textarea
          id={`resolution-${feedback.id}`}
          value={note}
          onChange={(event) => setNote(event.target.value)}
          rows={2}
          placeholder="记录核查依据、处理动作和结论；标记已解决时必须填写"
          className="mt-1.5 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
        />
      </div>

      {feedback.status !== "resolved" && (
        <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-3">
          <label className="text-xs font-medium text-slate-600" htmlFor={`action-${feedback.id}`}>
            处理动作
          </label>
          <select
            id={`action-${feedback.id}`}
            value={action}
            onChange={(event) => setAction(event.target.value as typeof action)}
            className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
          >
            <option value="confirm">确认结论，不修改记忆</option>
            {feedback.memory_status === "valid" && (
              <option value="correct">修正内容并建立新版本</option>
            )}
            {feedback.memory_status === "valid" && (
              <option value="invalidate">确认错误并标记失效</option>
            )}
          </select>

          {action === "correct" && feedback.memory_status === "valid" && (
            <div className="mt-2">
              <label className="text-xs text-slate-500" htmlFor={`corrected-${feedback.id}`}>
                修正后的记忆内容
              </label>
              <textarea
                id={`corrected-${feedback.id}`}
                value={correctedContent}
                onChange={(event) => setCorrectedContent(event.target.value)}
                rows={3}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
              />
              <p className="mt-1 text-xs text-slate-400">
                保存后原记忆失效，新记忆会保留原始来源与本次人工修正记录。
              </p>
            </div>
          )}
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        {feedback.status !== "reviewed" && (
          <button
            type="button"
            onClick={() => changeStatus("reviewed")}
            disabled={update.isPending}
            className="rounded-lg border border-blue-200 px-3 py-1.5 text-sm text-blue-700 hover:bg-blue-50 disabled:opacity-50"
          >
            标记已复核
          </button>
        )}
        {feedback.status !== "resolved" && (
          <button
            type="button"
            onClick={executeResolution}
            disabled={!canExecute}
            className="rounded-lg bg-brand-500 px-3 py-1.5 text-sm text-white hover:bg-brand-600 disabled:opacity-40"
          >
            {resolving ? "正在处理…" : "执行动作并完成"}
          </button>
        )}
        {feedback.status === "resolved" && (
          <button
            type="button"
            onClick={() => changeStatus("reviewed")}
            disabled={update.isPending}
            className="rounded-lg border border-slate-200 px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-50 disabled:opacity-50"
          >
            重新打开
          </button>
        )}
        {resolutionSucceeded && <span className="text-xs text-emerald-600">已保存 ✓</span>}
        {resolutionError && (
          <span className="text-xs text-red-600">{extractErrorMessage(resolutionError)}</span>
        )}
      </div>

      {feedback.resolved_at && (
        <p className="mt-3 text-xs text-slate-400">
          {feedback.resolved_by || "管理员"} 于 {new Date(feedback.resolved_at).toLocaleString()} 完成处理
        </p>
      )}
    </article>
  );
}

export default function FeedbackPage() {
  const [status, setStatus] = useState<FeedbackStatus | "all">("pending");
  const [feedbackType, setFeedbackType] = useState<FeedbackType | "all">("all");
  const [tenantId, setTenantId] = useState("");
  const [userId, setUserId] = useState("");

  const filters: FeedbackFilters = {
    status: status === "all" ? undefined : status,
    feedback_type: feedbackType === "all" ? undefined : feedbackType,
    tenant_id: tenantId.trim() || undefined,
    user_id: userId.trim() || undefined,
    limit: 100,
  };
  const { data, isLoading, isError, refetch } = useFeedbacks(filters);

  const controlClass =
    "h-10 rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-700 outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100";

  return (
    <div className="min-h-full bg-stone-50 px-8 py-9">
      <div className="mx-auto max-w-6xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h1 className="text-4xl font-bold text-slate-950">人工复核</h1>
            <p className="mt-2 text-sm text-slate-500">
              核查用户反馈，记录处理依据并关闭问题，形成可追溯的治理闭环。
            </p>
          </div>
          <button
            type="button"
            onClick={() => refetch()}
            className="h-10 rounded-lg border border-slate-300 px-4 text-sm text-slate-700 hover:bg-white"
          >
            刷新
          </button>
        </div>

        <section className="mt-7 flex flex-wrap gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <select value={status} onChange={(event) => setStatus(event.target.value as FeedbackStatus | "all")} className={controlClass}>
            <option value="pending">待处理</option>
            <option value="reviewed">已复核</option>
            <option value="resolved">已解决</option>
            <option value="all">全部状态</option>
          </select>
          <select value={feedbackType} onChange={(event) => setFeedbackType(event.target.value as FeedbackType | "all")} className={controlClass}>
            <option value="all">全部类型</option>
            {Object.entries(TYPE_LABELS).map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>
          <input value={tenantId} onChange={(event) => setTenantId(event.target.value)} placeholder="按租户 ID 筛选" className={controlClass} />
          <input value={userId} onChange={(event) => setUserId(event.target.value)} placeholder="按用户 ID 筛选" className={controlClass} />
          <span className="ml-auto self-center text-sm text-slate-400">
            当前 {data?.length ?? 0} 条
          </span>
        </section>

        <section className="mt-5 space-y-4">
          {isLoading ? (
            <Spinner />
          ) : isError ? (
            <EmptyState text="反馈列表加载失败，请检查后端和管理员凭证" />
          ) : !data?.length ? (
            <EmptyState text="当前筛选条件下没有反馈" />
          ) : (
            data.map((feedback) => <ReviewCard key={feedback.id} feedback={feedback} />)
          )}
        </section>
      </div>
    </div>
  );
}
