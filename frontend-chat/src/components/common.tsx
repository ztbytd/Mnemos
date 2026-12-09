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
      title="模型对是否准确抽取原文的判断，不代表该陈述在现实中为真的概率"
      aria-label={`模型抽取置信度 ${pct}%`}
    >
      抽取 {pct}%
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

export function EmptyState({ text }: { text: string }) {
  return (
    <div className="text-center text-slate-400 text-sm py-10 border border-dashed border-slate-200 rounded-lg">
      {text}
    </div>
  );
}
