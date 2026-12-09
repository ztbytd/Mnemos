import { useState } from "react";

import {
  useCreateFeedback,
  useCorrectMemory,
  useInvalidate,
  useMemoryAudits,
  useMemorySources,
  useMemoryTrace,
  useRollback,
} from "@/api/hooks";
import type { FeedbackType, MemoryListItem } from "@/api/types";
import {
  ConfidenceBadge,
  EmptyState,
  MemoryTypeTag,
  Spinner,
  StatusPill,
} from "@/components/common";

type Tab = "evidence" | "trace" | "audit" | "actions";

function EvidenceChain({ memoryId }: { memoryId: number }) {
  const { data, isLoading, isError } = useMemorySources(memoryId);
  if (isLoading) return <Spinner />;
  if (isError || !data) return <EmptyState text="无法加载证据链" />;
  if (data.source_events.length === 0)
    return <EmptyState text="该记忆无源事件" />;

  return (
    <div className="space-y-3">
      <p className="text-sm leading-5 text-slate-600">
        追溯到 L0 原始对话 (证据链) —— 可人工复核抽取是否准确
      </p>
      {data.source_events.map((ev) => (
        <div key={ev.event_id} className="border border-slate-200 rounded-lg p-3">
          <div className="mb-2 text-xs font-medium text-slate-600">
            {ev.event_type} · {new Date(ev.created_at).toLocaleString()}
          </div>
          <div className="bg-brand-50 rounded px-2 py-1.5 text-sm">
            <span className="text-brand-600 font-medium">
              {String((ev.content as { role?: string }).role ?? "user")}:
            </span>{" "}
            {String((ev.content as { text?: string }).text ?? JSON.stringify(ev.content))}
          </div>
          {ev.context && ev.context.length > 0 && (
            <div className="mt-2 space-y-1">
              <div className="text-xs font-medium text-slate-600">上下文:</div>
              {ev.context.map((c, i) => (
                <div key={i} className="border-l-2 border-slate-200 pl-2 text-sm leading-5 text-slate-700">
                  <span className="font-medium">
                    {String((c as { content?: { role?: string } }).content?.role ?? "")}
                  </span>{" "}
                  {String(
                    (c as { content?: { text?: string } }).content?.text ?? "",
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

function ConflictTimeline({ memoryId }: { memoryId: number }) {
  const { data, isLoading, isError } = useMemoryTrace(memoryId);
  if (isLoading) return <Spinner />;
  if (isError || !data) return <EmptyState text="无法加载冲突链路" />;
  if (data.chain.length <= 1)
    return <EmptyState text="该记忆无冲突历史 (未被取代，也未取代他人)" />;

  return (
    <div className="space-y-1">
      <p className="mb-3 text-sm leading-5 text-slate-600">
        记忆演进时间线 (旧 → 新)，失效节点灰显，体现"失效标记而非删除"
      </p>
      {data.chain.map((node, i) => {
        const invalid = node.valid_to !== null;
        return (
          <div key={node.memory_id} className="flex gap-3">
            <div className="flex flex-col items-center">
              <div
                className={`w-3 h-3 rounded-full ${
                  invalid ? "bg-slate-300" : "bg-brand-500"
                }`}
              />
              {i < data.chain.length - 1 && (
                <div className="w-0.5 flex-1 bg-slate-200 min-h-[24px]" />
              )}
            </div>
            <div className="min-w-0 flex-1 pb-4">
              <div className="flex items-center gap-2 mb-1">
                <MemoryTypeTag type={node.memory_type} />
                <ConfidenceBadge value={node.confidence} />
                <StatusPill status={invalid ? "invalid" : "valid"} />
              </div>
              <div
                className={`text-sm ${
                  invalid ? "line-through decoration-slate-400 text-slate-700" : "text-slate-800"
                }`}
              >
                {node.content}
              </div>
              <div className="mt-1 text-xs leading-5 text-slate-600">
                生效 {new Date(node.valid_from).toLocaleString()}
                {node.valid_to && ` · 失效 ${new Date(node.valid_to).toLocaleString()}`}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

const AUDIT_ACTION_LABELS: Record<string, string> = {
  manual_invalidate: "人工标记失效",
  manual_correct: "人工修正并建立新版本",
  rollback_supersede: "撤销取代关系",
};

function AuditTrail({ memoryId }: { memoryId: number }) {
  const { data, isLoading, isError } = useMemoryAudits(memoryId);
  if (isLoading) return <Spinner />;
  if (isError) return <EmptyState text="无法加载治理操作历史" />;
  if (!data?.length) return <EmptyState text="该记忆暂无人工治理操作" />;

  return (
    <div className="space-y-3">
      <p className="text-sm leading-5 text-slate-600">
        每次人工修正、失效和回滚都会保留操作人、原因以及变更前后快照。
      </p>
      {data.map((audit) => (
        <article key={audit.id} className="rounded-lg border border-slate-200 p-3">
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="text-sm font-medium text-slate-700">
                {AUDIT_ACTION_LABELS[audit.action] ?? audit.action}
              </div>
              <div className="mt-1 text-xs text-slate-600">
                操作者：{audit.operator || "系统"} · {new Date(audit.created_at).toLocaleString()}
              </div>
            </div>
            <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-500">
              #{audit.id}
            </span>
          </div>
          {audit.reason && (
            <p className="mt-2 rounded bg-amber-50 px-2 py-1.5 text-xs text-amber-800">
              {audit.reason}
            </p>
          )}
          <details className="mt-2 text-xs text-slate-500">
            <summary className="cursor-pointer select-none text-brand-600">查看变更快照</summary>
            <div className="mt-2 grid gap-2">
              <div>
                <div className="mb-1 font-medium">变更前</div>
                <pre className="max-h-40 overflow-auto rounded bg-slate-900 p-2 text-[11px] text-slate-100">
                  {JSON.stringify(audit.before_state, null, 2)}
                </pre>
              </div>
              <div>
                <div className="mb-1 font-medium">变更后</div>
                <pre className="max-h-40 overflow-auto rounded bg-slate-900 p-2 text-[11px] text-slate-100">
                  {JSON.stringify(audit.after_state, null, 2)}
                </pre>
              </div>
            </div>
          </details>
        </article>
      ))}
    </div>
  );
}

const FEEDBACK_TYPES: { value: FeedbackType; label: string }[] = [
  { value: "incorrect", label: "不正确" },
  { value: "outdated", label: "已过时" },
  { value: "conflict", label: "有冲突" },
  { value: "correct", label: "确认正确" },
];

function ActionsPanel({
  memory,
  onDone,
}: {
  memory: MemoryListItem;
  onDone: () => void;
}) {
  const [fbType, setFbType] = useState<FeedbackType>("incorrect");
  const [comment, setComment] = useState("");
  const [correctedContent, setCorrectedContent] = useState(memory.content);
  const [correctionReason, setCorrectionReason] = useState("");
  const feedback = useCreateFeedback();
  const rollback = useRollback();
  const invalidate = useInvalidate();
  const correct = useCorrectMemory();

  const canRollback = memory.status === "invalid" && memory.superseded_by_id !== null;
  const canInvalidate = memory.status === "valid";

  return (
    <div className="space-y-5">
      {/* 标记可疑 */}
      <div>
        <h4 className="text-sm font-semibold text-slate-700 mb-2">标记可疑 (反馈)</h4>
        <div className="flex flex-wrap gap-1.5 mb-2">
          {FEEDBACK_TYPES.map((f) => (
            <button
              key={f.value}
              onClick={() => setFbType(f.value)}
              className={`px-2.5 py-1 rounded text-xs ${
                fbType === f.value
                  ? "bg-brand-500 text-white"
                  : "bg-slate-100 text-slate-600"
              }`}
            >
              {f.label}
            </button>
          ))}
        </div>
        <textarea
          value={comment}
          onChange={(e) => setComment(e.target.value)}
          placeholder="备注 (可选)"
          className="w-full text-sm border border-slate-200 rounded-lg px-2 py-1.5 mb-2"
          rows={2}
        />
        <button
          onClick={() =>
            feedback.mutate(
              { memory_id: memory.id, feedback_type: fbType, comment, reporter: "admin" },
              { onSuccess: () => setComment("") },
            )
          }
          disabled={feedback.isPending}
          className="px-3 py-1.5 bg-amber-500 text-white rounded-lg text-sm hover:bg-amber-600 disabled:opacity-50"
        >
          提交反馈
        </button>
        {feedback.isSuccess && (
          <span className="text-green-600 text-xs ml-2">已提交 ✓</span>
        )}
      </div>

      {/* 回滚 / 失效 */}
      <div>
        <h4 className="text-sm font-semibold text-slate-700 mb-2">治理操作</h4>
        {canInvalidate && (
          <div className="mb-4 rounded-lg border border-brand-100 bg-brand-50/40 p-3">
            <label className="text-xs font-medium text-slate-700" htmlFor={`correct-content-${memory.id}`}>
              修正后的记忆
            </label>
            <textarea
              id={`correct-content-${memory.id}`}
              value={correctedContent}
              onChange={(event) => setCorrectedContent(event.target.value)}
              rows={3}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
            />
            <input
              value={correctionReason}
              onChange={(event) => setCorrectionReason(event.target.value)}
              placeholder="填写修正依据"
              className="mt-2 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
            />
            <button
              type="button"
              onClick={() =>
                correct.mutate(
                  {
                    memoryIntId: memory.id,
                    content: correctedContent.trim(),
                    reason: correctionReason.trim(),
                    memoryType: memory.memory_type,
                  },
                  { onSuccess: onDone },
                )
              }
              disabled={
                correct.isPending ||
                !correctionReason.trim() ||
                !correctedContent.trim() ||
                correctedContent.trim() === memory.content.trim()
              }
              className="mt-2 w-full rounded-lg bg-brand-500 px-3 py-2 text-sm text-white hover:bg-brand-600 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {correct.isPending ? "正在建立新版本…" : "保存修正并取代当前记忆"}
            </button>
            <p className="mt-2 text-sm leading-5 text-slate-600">
              原记忆不会被覆盖；系统会保留原始证据、修正事件和新旧版本关系。
            </p>
          </div>
        )}
        {canRollback && (
          <button
            onClick={() =>
              rollback.mutate(memory.id, { onSuccess: onDone })
            }
            disabled={rollback.isPending}
            className="w-full mb-2 px-3 py-2 bg-brand-500 text-white rounded-lg text-sm hover:bg-brand-600 disabled:opacity-50"
          >
            ↩ 一键回滚 (恢复此记忆，失效取代它的新记忆)
          </button>
        )}
        {canInvalidate && (
          <button
            onClick={() =>
              invalidate.mutate(
                { memoryIntId: memory.id, reason: "手动标记失效" },
                { onSuccess: onDone },
              )
            }
            disabled={invalidate.isPending}
            className="w-full px-3 py-2 border border-red-300 text-red-600 rounded-lg text-sm hover:bg-red-50 disabled:opacity-50"
          >
            ✕ 手动标记失效
          </button>
        )}
        {!canRollback && !canInvalidate && (
          <p className="text-sm text-slate-600">该记忆已失效且非被取代产生，无可用操作</p>
        )}
        {(rollback.isError || invalidate.isError || correct.isError) && (
          <p className="mt-1 text-sm text-red-700">
            操作失败: {String((rollback.error ?? invalidate.error ?? correct.error) as Error)}
          </p>
        )}
      </div>
    </div>
  );
}

export default function MemoryDetailDrawer({
  memory,
  onClose,
}: {
  memory: MemoryListItem | null;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<Tab>("evidence");
  if (!memory) return null;

  const tabs: { key: Tab; label: string }[] = [
    { key: "evidence", label: "证据链" },
    { key: "trace", label: "冲突链路" },
    { key: "audit", label: "操作历史" },
    { key: "actions", label: "操作" },
  ];

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div className="absolute inset-0 bg-black/20" onClick={onClose} />
      <div className="relative w-[480px] max-w-full bg-white h-full shadow-xl flex flex-col">
        <div className="px-5 py-4 border-b border-slate-200">
          <div className="flex items-start justify-between">
            <div className="flex items-center gap-2">
              <MemoryTypeTag type={memory.memory_type} />
              <ConfidenceBadge value={memory.confidence} />
              <StatusPill status={memory.status} />
            </div>
            <button onClick={onClose} className="text-slate-400 hover:text-slate-600">
              ✕
            </button>
          </div>
          <div
            className={`mt-2 text-sm ${
              memory.status === "invalid" ? "line-through text-slate-500" : "text-slate-800"
            }`}
          >
            {memory.content}
          </div>
          <div className="mt-1 break-all text-xs text-slate-600">
            Agent={memory.agent_id} · id={memory.id} · {memory.memory_id}
          </div>
        </div>

        <div className="flex border-b border-slate-200">
          {tabs.map((t) => (
            <button
              key={t.key}
              onClick={() => setTab(t.key)}
              className={`flex-1 py-2.5 text-sm ${
                tab === t.key
                  ? "border-b-2 border-brand-500 text-brand-600 font-medium"
                  : "text-slate-500"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-auto p-4">
          {tab === "evidence" && <EvidenceChain memoryId={memory.id} />}
          {tab === "trace" && <ConflictTimeline memoryId={memory.id} />}
          {tab === "audit" && <AuditTrail memoryId={memory.id} />}
          {tab === "actions" && <ActionsPanel memory={memory} onDone={onClose} />}
        </div>
      </div>
    </div>
  );
}
