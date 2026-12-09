import type { ReactNode } from "react";

export function ConfidenceBadge({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  const color =
    value >= 0.8
      ? "bg-green-100 text-green-700"
      : value >= 0.5
        ? "bg-amber-100 text-amber-700"
        : "bg-red-100 text-red-700";
  return (
    <span
      className={`inline-block px-2 py-0.5 rounded text-xs font-medium ${color}`}
      title="抽取模型对这条结构化结果的判断分，不代表事实真实性概率"
      aria-label={`抽取置信度 ${pct}%`}
    >
      抽取 {pct}%
    </span>
  );
}

export function StatusPill({ status }: { status: string }) {
  const valid = status === "valid";
  return (
    <span
      className={`inline-block shrink-0 whitespace-nowrap px-2 py-0.5 rounded-full text-xs font-medium ${
        valid ? "bg-green-100 text-green-700" : "bg-slate-100 text-slate-700"
      }`}
    >
      {valid ? "生效中" : "已失效"}
    </span>
  );
}

const MEMORY_TYPE_LABELS: Record<string, string> = {
  fact: "事实",
  preference: "偏好",
  event: "事件",
  profile: "画像",
  goal: "目标",
};

export function MemoryTypeTag({ type }: { type: string }) {
  return (
    <span className="inline-block px-2 py-0.5 rounded text-xs bg-brand-50 text-brand-700">
      {MEMORY_TYPE_LABELS[type] ?? type}
    </span>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-slate-400 text-sm py-6 justify-center">
      <span className="inline-block w-4 h-4 border-2 border-brand-500 border-t-transparent rounded-full animate-spin" />
      {label ?? "加载中..."}
    </div>
  );
}

export function EmptyState({ text }: { text: string }) {
  return (
    <div className="text-center text-slate-400 text-sm py-10 border border-dashed border-slate-200 rounded-lg">
      {text}
    </div>
  );
}

export function Card({
  title,
  extra,
  children,
  className = "",
}: {
  title?: ReactNode;
  extra?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`bg-white rounded-xl border border-slate-200 shadow-sm ${className}`}
    >
      {title && (
        <div className="flex items-center justify-between px-4 py-3 border-b border-slate-100">
          <h3 className="font-semibold text-slate-700">{title}</h3>
          {extra}
        </div>
      )}
      <div className="p-4">{children}</div>
    </div>
  );
}

export function StatTile({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
}) {
  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4">
      <div className="text-xs text-slate-400">{label}</div>
      <div className="text-2xl font-bold text-slate-800 mt-1">{value}</div>
      {hint && <div className="text-xs text-slate-400 mt-1">{hint}</div>}
    </div>
  );
}
