import { useState } from "react";

import {
  useFailedExtractionTasks,
  useHealth,
  useOperationsOverview,
  useRetryExtractionTask,
} from "@/api/hooks";
import type {
  FailedExtractionTask,
  OperationAlert,
  OperationsOverviewResponse,
} from "@/api/types";
import { extractErrorMessage } from "@/api/client";
import { Spinner } from "@/components/common";

function RefreshIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-4 w-4">
      <path d="M20 11a8.1 8.1 0 0 0-15.5-2M4 5v4h4" />
      <path d="M4 13a8.1 8.1 0 0 0 15.5 2M20 19v-4h-4" />
    </svg>
  );
}

function ServiceErrorIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-8 w-8">
      <rect x="3" y="4" width="18" height="13" rx="2" />
      <path d="M8 21h8M12 17v4M8.5 9.5l7 0M12 7v5" />
    </svg>
  );
}

function EmptyAlertIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-8 w-8">
      <circle cx="12" cy="12" r="8.5" />
      <path d="m8.5 12.5 2.2 2.2 4.8-5" />
    </svg>
  );
}

function MetricCard({ label, value, suffix }: { label: string; value: string; suffix?: string }) {
  return (
    <div className="min-h-32 rounded-lg border border-slate-100 bg-white px-6 py-5 shadow-sm">
      <div className="text-base text-slate-600">{label}</div>
      <div className="mt-5 text-3xl font-semibold text-slate-800">
        {value}
        {suffix && <span className="ml-1 text-base font-normal text-slate-500">{suffix}</span>}
      </div>
    </div>
  );
}

function formatDuration(value: number | null): string {
  if (value == null) return "--";
  if (value < 60) return `${value} 秒`;
  if (value < 3600) return `${Math.floor(value / 60)} 分钟`;
  return `${Math.floor(value / 3600)} 小时 ${Math.floor((value % 3600) / 60)} 分钟`;
}

function QueueStatusPanel({ data }: { data: OperationsOverviewResponse }) {
  const styles = {
    healthy: "border-emerald-200 bg-emerald-50 text-emerald-800",
    busy: "border-blue-200 bg-blue-50 text-blue-800",
    warning: "border-amber-200 bg-amber-50 text-amber-900",
    error: "border-red-200 bg-red-50 text-red-800",
  } as const;
  const labels = { healthy: "正常", busy: "处理中", warning: "需关注", error: "有失败" } as const;
  const state = data.queue_status as keyof typeof styles;

  return (
    <div className={`mt-6 flex items-center justify-between gap-4 rounded-lg border px-5 py-4 ${styles[state] ?? styles.warning}`}>
      <div>
        <p className="font-medium">抽取队列 · {labels[state] ?? "需关注"}</p>
        <p className="mt-1 text-sm opacity-80">{data.queue_message}</p>
      </div>
      <div className="shrink-0 text-right text-xs opacity-75">
        <div>最久等待：{formatDuration(data.oldest_pending_seconds)}</div>
        <div className="mt-1">最久处理：{formatDuration(data.oldest_processing_seconds)}</div>
      </div>
    </div>
  );
}

function StagePerformancePanel({ data }: { data: OperationsOverviewResponse }) {
  return (
    <section className="mt-6 rounded-lg border border-slate-200 bg-white px-7 py-7 shadow-sm">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">今日阶段性能</h2>
          <p className="mt-1 text-sm text-slate-500">
            对话、记忆与异步抽取分阶段统计；无样本时不以 0 代替。
          </p>
        </div>
        <p className="text-sm text-slate-500">
          Embedding 外部请求 {data.embedding_request_count} 次 · 处理文本 {data.embedding_text_count} 条
        </p>
      </div>
      <p className="mt-5 text-sm font-medium text-slate-600 lg:hidden">
        表格可左右滑动，查看 P95 与样本数。
      </p>
      <div className="mt-2 overflow-x-auto lg:mt-5" role="region" aria-label="阶段性能明细，可横向滚动" tabIndex={0}>
        <table className="w-full min-w-[680px] text-left text-sm">
          <thead className="border-b border-slate-200 text-slate-500">
            <tr>
              <th className="px-3 py-3 font-medium">阶段</th>
              <th className="px-3 py-3 text-right font-medium">平均</th>
              <th className="px-3 py-3 text-right font-medium">P95</th>
              <th className="px-3 py-3 text-right font-medium">样本数</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {data.latency_stages.map((stage) => (
              <tr key={stage.key}>
                <td className="px-3 py-3 text-slate-700">{stage.label}</td>
                <td className="px-3 py-3 text-right text-slate-600">
                  {stage.average_ms == null ? "--" : `${Math.round(stage.average_ms)} ms`}
                </td>
                <td className="px-3 py-3 text-right text-slate-600">
                  {stage.p95_ms == null ? "--" : `${Math.round(stage.p95_ms)} ms`}
                </td>
                <td className="px-3 py-3 text-right text-slate-500">{stage.sample_count}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function FailedTaskList({ tasks }: { tasks: FailedExtractionTask[] }) {
  const retry = useRetryExtractionTask();
  const [notice, setNotice] = useState("");

  if (!tasks.length) return null;

  async function retryTask(taskId: number) {
    setNotice("");
    try {
      const result = await retry.mutateAsync(taskId);
      setNotice(result.message);
    } catch (error) {
      setNotice(extractErrorMessage(error));
    }
  }

  return (
    <section className="mt-6 rounded-lg border border-red-200 bg-white px-7 py-7 shadow-sm">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">失败任务</h2>
          <p className="mt-1 text-sm text-slate-500">确认模型凭证或依赖恢复后，再人工重投。</p>
        </div>
        {notice && <p className="text-sm text-slate-600">{notice}</p>}
      </div>
      <p className="mt-5 text-sm font-medium text-slate-600 lg:hidden">
        表格可左右滑动，查看失败原因与重试操作。
      </p>
      <div className="mt-2 overflow-x-auto lg:mt-5" role="region" aria-label="失败任务明细，可横向滚动" tabIndex={0}>
        <table className="w-full min-w-[760px] text-left text-sm">
          <thead className="border-b border-slate-200 text-slate-500">
            <tr>
              <th className="px-3 py-3 font-medium">任务</th>
              <th className="px-3 py-3 font-medium">租户 / 用户</th>
              <th className="px-3 py-3 font-medium">失败原因</th>
              <th className="px-3 py-3 font-medium">重试</th>
              <th className="px-3 py-3 text-right font-medium">操作</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {tasks.map((task) => (
              <tr key={task.id} className="align-top">
                <td className="px-3 py-4 text-slate-700">#{task.id}</td>
                <td className="px-3 py-4">
                  <div className="text-slate-700">{task.tenant_id}</div>
                  <div className="mt-1 text-xs text-slate-400">{task.user_id}</div>
                </td>
                <td className="max-w-md px-3 py-4 text-slate-600">
                  <span className="line-clamp-3 break-all">{task.error_message || "未记录错误信息"}</span>
                </td>
                <td className="px-3 py-4 text-slate-600">{task.retry_count} / {task.max_retries}</td>
                <td className="px-3 py-4 text-right">
                  <button
                    type="button"
                    onClick={() => retryTask(task.id)}
                    disabled={retry.isPending}
                    className="rounded-lg border border-slate-300 px-3 py-2 text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {retry.isPending && retry.variables === task.id ? "重投中…" : "重新投递"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function HealthPanel() {
  const { data, isLoading, isError } = useHealth();
  if (isLoading) return <Spinner />;
  if (isError || !data) {
    return (
      <div className="flex min-h-64 flex-col items-center justify-center text-center">
        <div className="mb-5 flex h-[72px] w-[72px] items-center justify-center rounded-full bg-red-100 text-red-800">
          <ServiceErrorIcon />
        </div>
        <h3 className="text-lg font-medium text-slate-800">无法获取服务健康状态</h3>
        <p className="mt-1 text-sm text-slate-500">GET /health 请求失败，后端可能未启动。</p>
      </div>
    );
  }

  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {Object.entries(data.services).map(([name, service]) => {
        const healthy = service.status === "healthy";
        return (
          <div key={name} className="flex items-center justify-between border border-slate-200 px-4 py-3 text-sm">
            <span className="font-medium text-slate-700">{name}</span>
            <span className={healthy ? "text-emerald-700" : "text-red-700"}>
              {healthy ? "正常" : "异常"}
              {service.latency_ms != null && <span className="ml-2 text-slate-400">{service.latency_ms} ms</span>}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function describeAlert(message: string) {
  const slowFirstToken = message.match(
    /^POST (\S+) first token took ([\d.]+) ms \(threshold: ([\d.]+) ms; full stream: ([\d.]+) ms\)$/,
  );
  if (!slowFirstToken) return null;
  return {
    title: "流式回答首字响应偏慢",
    metrics: `首字 ${Math.round(Number(slowFirstToken[2]))} ms · 阈值 ${Math.round(Number(slowFirstToken[3]))} ms · 全程 ${Math.round(Number(slowFirstToken[4]))} ms`,
    endpoint: `POST ${slowFirstToken[1]}`,
  };
}

function AlertList({ alerts }: { alerts: OperationAlert[] }) {
  if (!alerts.length) {
    return (
      <div className="flex min-h-56 flex-col items-center justify-center text-center">
        <div className="mb-5 flex h-[72px] w-[72px] items-center justify-center rounded-full bg-slate-50 text-slate-500">
          <EmptyAlertIcon />
        </div>
        <h3 className="text-lg font-medium text-slate-800">暂无告警记录</h3>
        <p className="mt-1 text-sm text-slate-500">当前没有慢请求或服务异常记录。</p>
      </div>
    );
  }

  return (
    <div className="divide-y divide-slate-100">
      {alerts.map((alert) => {
        const summary = describeAlert(alert.message);
        return (
          <div key={alert.id} className="flex items-start justify-between gap-4 py-4 text-sm">
            <div className="min-w-0 flex-1">
              <p className="font-medium text-slate-800">{summary?.title ?? alert.message}</p>
              {summary && (
                <>
                  <p className="mt-1 text-slate-700">{summary.metrics}</p>
                  <p className="mt-1 break-all text-xs text-slate-600">{summary.endpoint}</p>
                  <details className="mt-2 text-xs text-slate-600">
                    <summary className="cursor-pointer font-medium text-brand-700">查看原始告警</summary>
                    <p className="mt-1 break-all rounded bg-slate-50 p-2">{alert.message}</p>
                  </details>
                </>
              )}
              <p className="mt-1 break-all text-xs text-slate-600">
                {alert.tenant_id
                  ? `租户: ${alert.tenant_name ? `${alert.tenant_name}（${alert.tenant_id}）` : alert.tenant_id} · `
                  : ""}
                {new Date(alert.created_at).toLocaleString()}
              </p>
            </div>
            <span className={`shrink-0 rounded-full px-2 py-0.5 text-xs font-medium ${
              alert.severity === "error"
                ? "bg-red-50 text-red-800"
                : "bg-amber-50 text-amber-800"
            }`}>
              {alert.severity === "error" ? "错误" : "警告"}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export default function OpsPage() {
  const overview = useOperationsOverview();
  const health = useHealth();
  const failedTasks = useFailedExtractionTasks((overview.data?.queue_failed ?? 0) > 0);
  const [refreshing, setRefreshing] = useState(false);

  async function refresh() {
    setRefreshing(true);
    await Promise.all([overview.refetch(), health.refetch()]);
    setRefreshing(false);
  }

  const data = overview.data;
  return (
    <div className="min-h-full bg-stone-50 px-8 py-9">
      <div className="mx-auto max-w-6xl">
        <div className="flex items-center justify-between gap-4">
          <h1 className="text-4xl font-bold text-slate-950">运维监控</h1>
          <button
            type="button"
            onClick={refresh}
            disabled={refreshing}
            className="inline-flex h-11 items-center gap-2 rounded-lg border border-slate-300 px-4 text-sm text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <RefreshIcon />
            刷新
          </button>
        </div>

        <section className="mt-8 grid gap-4 md:grid-cols-3">
          <MetricCard label="在线租户" value={data ? String(data.online_tenants) : "--"} />
          <MetricCard label="今日请求数" value={data ? String(data.today_request_count) : "--"} />
          <MetricCard
            label="平均延迟"
            value={data?.average_latency_ms != null ? String(Math.round(data.average_latency_ms)) : "--"}
            suffix={data?.average_latency_ms != null ? "ms" : undefined}
          />
          <MetricCard
            label="待抽取任务"
            value={data ? String(data.queue_pending) : "--"}
            suffix={
              data?.oldest_pending_seconds != null
                ? `最久 ${data.oldest_pending_seconds}s`
                : undefined
            }
          />
          <MetricCard label="处理中任务" value={data ? String(data.queue_processing) : "--"} />
          <MetricCard label="失败任务" value={data ? String(data.queue_failed) : "--"} />
        </section>

        {data && <QueueStatusPanel data={data} />}

        {data && <StagePerformancePanel data={data} />}

        <FailedTaskList tasks={failedTasks.data ?? []} />

        <section className="mt-8 rounded-lg border border-slate-200 bg-white px-7 py-7 shadow-sm">
          <h2 className="text-2xl font-bold text-slate-900">服务健康</h2>
          <div className="mt-6">
            <HealthPanel />
          </div>
        </section>

        <section className="mt-6 rounded-lg border border-slate-200 bg-white px-7 py-7 shadow-sm">
          <h2 className="text-2xl font-bold text-slate-900">近期告警</h2>
          <div className="mt-6">
            {overview.isLoading ? <Spinner /> : <AlertList alerts={data?.alerts ?? []} />}
          </div>
        </section>
      </div>
    </div>
  );
}


