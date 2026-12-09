import { useEffect, useMemo, useRef, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  useCreateEvalRun,
  useEvalDatasets,
  useEvalRun,
  useEvalRuns,
} from "@/api/hooks";
import type { EvalMetrics, EvalRunDetail, EvalRunSummary } from "@/api/types";
import { extractErrorMessage } from "@/api/client";
import { EmptyState, Spinner } from "@/components/common";

const STATUS_LABELS: Record<EvalRunSummary["status"], string> = {
  running: "运行中",
  completed: "完成",
  failed: "失败",
};

const STATUS_COLORS: Record<EvalRunSummary["status"], string> = {
  running: "text-amber-700",
  completed: "text-emerald-700",
  failed: "text-red-700",
};

function PlayIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-4 w-4">
      <path d="m8 5 11 7-11 7V5Z" />
    </svg>
  );
}

function DetailIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-5 w-5">
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  );
}

function formatPercent(value: number | null | undefined) {
  return value == null ? "--" : (value * 100).toFixed(1);
}

function primaryScore(run: EvalRunSummary | undefined) {
  return run?.summary?.answer_keyword_accuracy ?? run?.summary?.f1_score;
}

function getFriendlyError(error: unknown) {
  const detail = extractErrorMessage(error);
  if (/Request failed with status code 5\d\d|Network Error/i.test(detail)) {
    return {
      message: "服务暂时无法创建评测任务，请确认后端服务、评测数据集和模型配置后重试。",
      detail,
    };
  }
  return { message: detail, detail: null };
}

function ProgressMetric({ label, value }: { label: string; value: number }) {
  const percent = Math.max(0, Math.min(100, value * 100));
  return (
    <div>
      <div className="flex items-baseline justify-between gap-4 text-sm">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="text-lg font-semibold text-slate-800">{percent.toFixed(1)}</span>
      </div>
      <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-slate-100">
        <div className="h-full rounded-full bg-brand-500" style={{ width: `${percent}%` }} />
      </div>
    </div>
  );
}

function Overview({ runs }: { runs: EvalRunSummary[] }) {
  const completed = useMemo(
    () =>
      runs
        .filter((run) => run.status === "completed" && run.summary)
        .sort(
          (left, right) =>
            new Date(left.started_at).getTime() - new Date(right.started_at).getTime(),
        ),
    [runs],
  );
  const latest = completed.at(-1);
  const previous = completed.at(-2);
  const scoreChange =
    latest?.summary && previous?.summary
      ? ((primaryScore(latest) ?? 0) - (primaryScore(previous) ?? 0)) * 100
      : null;
  const trendData = completed.slice(-6).map((run, index) => ({
    label: `#${completed.length - Math.min(completed.length, 6) + index + 1}`,
    score: Number(((primaryScore(run) ?? 0) * 100).toFixed(1)),
  }));

  return (
    <section className="mt-8">
      <p className="mb-3 text-sm text-slate-500">全局概览 · 全部运行</p>
      <div className="rounded-lg border border-slate-200 bg-white p-7 shadow-sm">
        <div className="grid grid-cols-2 gap-x-6 gap-y-5 md:grid-cols-4">
          <div>
            <p className="text-sm text-slate-500">最近得分</p>
            <p className="mt-2 text-3xl font-semibold text-slate-950">
              {formatPercent(primaryScore(latest))}
            </p>
          </div>
          <div>
            <p className="text-sm text-slate-500">对比上次</p>
            <p className={scoreChange == null || scoreChange >= 0 ? "mt-2 text-3xl font-semibold text-emerald-700" : "mt-2 text-3xl font-semibold text-red-700"}>
              {scoreChange == null ? "--" : `${scoreChange >= 0 ? "+" : ""}${scoreChange.toFixed(1)}`}
            </p>
          </div>
          <div>
            <p className="text-sm text-slate-500">累计运行次数</p>
            <p className="mt-2 text-3xl font-semibold text-slate-950">{runs.length}</p>
          </div>
          <div>
            <p className="text-sm text-slate-500">最近用例数</p>
            <p className="mt-2 text-3xl font-semibold text-slate-950">
              {latest?.summary?.total_queries ?? "--"}
            </p>
          </div>
        </div>

        <div className="mt-7 h-56">
          {trendData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trendData} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
                <CartesianGrid stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 12 }} />
                <YAxis domain={["dataMin - 2", "dataMax + 2"]} axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 12 }} />
                <Tooltip formatter={(value: number) => [`${value.toFixed(1)}`, "回答准确率"]} />
                <Line type="monotone" dataKey="score" stroke="#2f78d6" strokeWidth={3} dot={{ r: 4, fill: "#2f78d6" }} activeDot={{ r: 5 }} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <EmptyState text="暂无已完成评测" />
          )}
        </div>
      </div>
    </section>
  );
}

function RunList({
  runs,
  selectedRunId,
  onSelect,
}: {
  runs: EvalRunSummary[];
  selectedRunId: string | null;
  onSelect: (runId: string) => void;
}) {
  if (!runs.length) return <EmptyState text="暂无评测记录" />;

  return (
    <div className="divide-y divide-slate-200">
      {runs.map((run) => {
        const selected = run.run_id === selectedRunId;
        return (
          <button
            key={run.run_id}
            type="button"
            onClick={() => onSelect(run.run_id)}
            className={`w-full border-l-4 px-5 py-4 text-left transition-colors ${
              selected
                ? "border-brand-500 bg-brand-50"
                : "border-transparent bg-white hover:bg-slate-50"
            }`}
          >
            <div className="flex items-center justify-between gap-3">
              <span className="font-semibold text-slate-800">{run.dataset}</span>
              <span className={`text-sm ${STATUS_COLORS[run.status]}`}>{STATUS_LABELS[run.status]}</span>
            </div>
            <p className="mt-1 text-sm text-slate-500">
              {new Date(run.started_at).toLocaleString()}
              {run.summary ? ` · 得分 ${formatPercent(primaryScore(run))}` : ""}
            </p>
          </button>
        );
      })}
    </div>
  );
}

function RunDetail({
  runId,
  run,
  isLoading,
  error,
}: {
  runId: string | null;
  run: EvalRunDetail | undefined;
  isLoading: boolean;
  error: unknown;
}) {
  if (!runId) return <EmptyState text="选择一次运行查看详细指标" />;
  if (isLoading) return <Spinner />;
  if (error) return <EmptyState text={`获取运行结果失败: ${extractErrorMessage(error)}`} />;
  if (!run) return <EmptyState text="暂无评测结果" />;
  if (run.status === "running") return <Spinner label="评测运行中" />;
  if (run.status === "failed") return <EmptyState text={`评测失败: ${run.error ?? "未知错误"}`} />;
  if (!run.result) return <EmptyState text="暂无评测结果" />;

  const metrics: EvalMetrics = run.result;
  return (
    <div className="p-6">
      <div className="flex items-start gap-3">
        <span className="mt-1 text-brand-600"><DetailIcon /></span>
        <div>
          <h2 className="text-2xl font-bold text-slate-950">评测维度</h2>
          <p className="mt-1 text-sm text-slate-500">{metrics.dataset.name} · {run.run_id}</p>
        </div>
      </div>

      <div className="mt-8 space-y-6">
        {metrics.answer.keyword_accuracy != null && (
          <ProgressMetric label="回答准确率（关键事实覆盖）" value={metrics.answer.keyword_accuracy} />
        )}
        {metrics.retrieval_applicable && (
          <>
            <ProgressMetric label="检索准确率" value={metrics.accuracy.accuracy} />
            <ProgressMetric label="检索召回率" value={metrics.accuracy.recall} />
            <ProgressMetric label="检索 F1" value={metrics.accuracy.f1_score} />
          </>
        )}
      </div>

      <dl className="mt-8 grid grid-cols-2 gap-x-5 gap-y-5 border-t border-slate-100 pt-6 text-sm">
        <div>
          <dt className="text-slate-500">P95 延迟</dt>
          <dd className="mt-1 text-lg font-semibold text-slate-800">{metrics.performance.p95_latency_ms} ms</dd>
        </div>
        <div>
          <dt className="text-slate-500">成功率</dt>
          <dd className="mt-1 text-lg font-semibold text-slate-800">{formatPercent(metrics.summary.success_rate)}%</dd>
        </div>
        <div>
          <dt className="text-slate-500">查询数</dt>
          <dd className="mt-1 text-lg font-semibold text-slate-800">{metrics.summary.total_queries}</dd>
        </div>
        <div>
          <dt className="text-slate-500">预估成本</dt>
          <dd className="mt-1 text-lg font-semibold text-slate-800">
            {metrics.cost.estimated_cost_usd == null ? "未配置价格" : `$${metrics.cost.estimated_cost_usd}`}
          </dd>
        </div>
      </dl>
    </div>
  );
}

export default function EvalPage() {
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [dataset, setDataset] = useState("");
  const [mode, setMode] = useState<EvalRunSummary["mode"]>("full");
  const [notice, setNotice] = useState<{ tone: "success" | "error" | "info"; title: string; message: string; detail?: string | null } | null>(null);
  const announcedRun = useRef<string | null>(null);
  const { data: datasets, error: datasetsError } = useEvalDatasets();
  const { data: runs, isLoading: runsLoading } = useEvalRuns();
  const createRun = useCreateEvalRun();
  const availableDatasets = datasets ?? [];
  const activeDataset = availableDatasets.includes(dataset) ? dataset : availableDatasets[0] ?? "";

  const orderedRuns = useMemo(
    () => [...(runs ?? [])].sort((left, right) => new Date(right.started_at).getTime() - new Date(left.started_at).getTime()),
    [runs],
  );
  const activeRunId = selectedRunId ?? orderedRuns[0]?.run_id ?? null;
  const selectedRun = useEvalRun(activeRunId);

  useEffect(() => {
    const run = selectedRun.data;
    if (!run || run.status === "running") return;

    const runStatus = `${run.run_id}:${run.status}`;
    if (announcedRun.current === runStatus) return;
    announcedRun.current = runStatus;
    setNotice({
      tone: run.status === "completed" ? "success" : "error",
      title: run.status === "completed" ? "评测已完成" : "评测运行失败",
      message:
        run.status === "completed"
          ? "运行结果已更新。"
          : run.error ?? "服务端未返回具体错误。",
    });
  }, [selectedRun.data]);

  function launch() {
    if (!activeDataset) return;
    setNotice(null);
    createRun.mutate(
      { dataset: activeDataset, mode },
      {
        onSuccess: ({ run_id }) => {
          setSelectedRunId(run_id);
          setNotice({
            tone: "info",
            title: "评测任务已创建",
            message: "任务正在后台运行，完成后将自动更新结果。",
          });
        },
        onError: (error) => {
          const friendlyError = getFriendlyError(error);
          setNotice({
            tone: "error",
            title: "暂时无法创建评测",
            message: friendlyError.message,
            detail: friendlyError.detail,
          });
        },
      },
    );
  }

  return (
    <div className="min-h-full bg-stone-50 px-4 py-7 sm:px-8 sm:py-9">
      <div className="mx-auto max-w-6xl">
        <h1 className="text-4xl font-bold text-slate-950">系统评估</h1>

        <section className="mt-6 space-y-4 rounded-lg bg-white px-6 py-5 shadow-sm">
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] xl:items-end">
            <div className="min-w-0">
              <label htmlFor="eval-dataset" className="mb-1.5 block text-sm font-medium text-slate-700">数据集</label>
              <select
                id="eval-dataset"
                value={activeDataset}
                onChange={(event) => setDataset(event.target.value)}
                disabled={!activeDataset}
                className="h-12 w-full min-w-0 rounded-lg border border-slate-200 bg-white px-4 text-base text-slate-800 outline-none focus:border-brand-500"
              >
                {!activeDataset && <option value="">暂无数据集</option>}
                {availableDatasets.map((item) => (
                  <option key={item} value={item}>{item}</option>
                ))}
              </select>
            </div>
            <div className="min-w-0">
              <label htmlFor="eval-mode" className="mb-1.5 block text-sm font-medium text-slate-700">模式</label>
              <select
                id="eval-mode"
                value={mode}
                onChange={(event) => setMode(event.target.value as EvalRunSummary["mode"])}
                className="h-12 w-full min-w-0 rounded-lg border border-slate-200 bg-white px-4 text-base text-slate-800 outline-none focus:border-brand-500"
              >
                <option value="full">完整 Mnemos</option>
                <option value="history_concat">历史消息直接拼接</option>
                <option value="vector_only">仅向量检索</option>
                <option value="keyword_only">仅关键词检索</option>
                <option value="no_intent">关闭意图路由</option>
                <option value="no_temporal">关闭时序检索</option>
                <option value="open_source">代表性开源记忆系统</option>
              </select>
            </div>
            <button
              type="button"
              onClick={launch}
              disabled={createRun.isPending || !activeDataset}
              className="inline-flex h-12 items-center justify-center gap-2 rounded-lg bg-slate-950 px-5 text-base font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60 sm:col-span-2 xl:col-span-1"
            >
              <PlayIcon />
              {createRun.isPending ? "正在提交" : "运行评测"}
            </button>
          </div>
          {!activeDataset && (
            <p className="text-sm text-slate-600">
              {datasetsError ? "数据集列表加载失败，请检查后端服务。" : "暂无评测数据集，添加真实数据集后才能运行评测。"}
            </p>
          )}
          {notice && (
            <div
              role={notice.tone === "error" ? "alert" : "status"}
              className={`rounded-lg border px-4 py-3 text-sm ${
                notice.tone === "error"
                  ? "border-red-200 bg-red-50 text-red-800"
                  : notice.tone === "success"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                    : "border-brand-200 bg-brand-50 text-brand-800"
              }`}
            >
              <p className="font-medium">{notice.title}</p>
              <p className="mt-1">{notice.message}</p>
              {notice.detail && (
                <details className="mt-2 text-xs">
                  <summary className="cursor-pointer">技术详情</summary>
                  <p className="mt-1 break-all">{notice.detail}</p>
                </details>
              )}
            </div>
          )}
        </section>

        <Overview runs={orderedRuns} />

        <section className="mt-8">
          <p className="mb-3 text-sm text-slate-500">单次运行详情</p>
          <div className="grid overflow-hidden rounded-lg border border-slate-200 bg-white shadow-sm lg:grid-cols-[minmax(300px,0.9fr)_minmax(0,1.1fr)]">
            <div className="border-b border-slate-200 lg:border-b-0 lg:border-r">
              <h2 className="border-b border-slate-200 px-5 py-5 text-xl font-semibold text-slate-900">运行记录</h2>
              {runsLoading ? <Spinner /> : <RunList runs={orderedRuns} selectedRunId={activeRunId} onSelect={setSelectedRunId} />}
            </div>
            <RunDetail
              runId={activeRunId}
              run={selectedRun.data}
              isLoading={selectedRun.isLoading}
              error={selectedRun.error}
            />
          </div>
        </section>
      </div>
    </div>
  );
}



