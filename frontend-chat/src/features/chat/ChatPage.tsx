import { useEffect, useRef, useState } from "react";

import {
  extractErrorMessage,
  isAuthenticationError,
  streamChat,
  writeMemory,
} from "@/api/client";
import { useMemoryStatus, useTenants } from "@/api/hooks";
import type {
  ChatResponse,
  ChatStreamMeta,
  MemoryProcessingStatus,
} from "@/api/types";
import BrandIcon from "@/components/BrandIcon";
import { ConfidenceBadge, EmptyState, MemoryTypeTag } from "@/components/common";
import IdentityBar from "@/features/identity/IdentityBar";
import {
  chatHistoryStorageKey,
  readStoredChat,
  type Msg,
  writeStoredChat,
} from "@/features/chat/chatStorage";
import { useSession } from "@/store/session";

type AnswerMode = "memory" | "plain" | "compare";
type InteractionMode = "chat" | "memory";

interface StreamingCompareState {
  question: string;
  withReply: string;
  withoutReply: string;
  withMeta: ChatStreamMeta | null;
}

const ANSWER_MODES: { value: AnswerMode; label: string; title: string }[] = [
  { value: "memory", label: "记忆开启", title: "使用已召回的长期记忆回答" },
  { value: "plain", label: "记忆关闭", title: "不召回长期记忆，直接回答" },
  { value: "compare", label: "对比回答", title: "同时生成记忆开启和关闭两份回答" },
];

const INTERACTION_MODES: {
  value: InteractionMode;
  label: string;
  title: string;
}[] = [
  { value: "chat", label: "对话验收", title: "模拟真实 Agent：生成回答并在后台提取记忆" },
  { value: "memory", label: "写入验收", title: "只测试 write、抽取队列和结构化结果" },
];

const MEMORY_PANEL_STORAGE_KEY = "mnemos-memory-panel-open-v2";
const DEFAULT_AGENT_ID = "frontend-chat";

function createSessionId(): string {
  return crypto.randomUUID();
}

function agentIdLabel(agentId: string): string {
  return `Agent：${agentId}`;
}

function memoryStatusLabel(
  status: MemoryProcessingStatus,
  memoryCount: number,
  retractedCount = 0,
): string {
  if (status === "completed") {
    const added = `本轮新增 ${memoryCount} 条记忆`;
    return retractedCount > 0 ? `${added}，撤回 ${retractedCount} 条记忆` : added;
  }
  if (status === "retracted") return `本轮撤回 ${retractedCount} 条记忆`;
  if (status === "skipped") return "本轮消息未提取出新记忆";
  if (status === "failed") return "记忆整理失败，可稍后重试";
  return "正在从本轮消息提取记忆";
}

function memoryStatusTone(status: MemoryProcessingStatus): string {
  if (status === "failed") return "text-red-500";
  if (status === "completed") return "text-green-600";
  return "text-amber-600";
}

function citationStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    linked: "来源指针有效，语义仍需核对",
    inference_basis: "有限判断的依据来源",
    bridge_context: "实体定位线索",
    partial: "来源对原问题仅部分支持",
    contradiction: "相反证据",
    uncited: "未标注来源",
    invalid_id: "引用的记忆 ID 无效",
    invalid_format: "引用标记格式错误",
    source_unavailable: "来源原文或定位区间不足",
    source_not_visible: "来源已读取，但原文未进入回答上下文",
    source_link_only: "仅关联来源，未定位事实原句",
    l0_id_mentioned: "直接提及原始事件 ID",
    l0_quote_match: "原话逐字匹配",
    not_claim: "非事实片段，无需来源",
    current_input: "复述本轮用户输入，无需记忆引用",
    ambiguous_source: "原话匹配多个记忆，需明确来源",
  };
  return labels[status] ?? status;
}

function claimSupportLabel(verdict: string | undefined): string | null {
  const labels: Record<string, string> = {
    supported: "模型初审：整句获支持",
    partial: "模型初审：仅部分支持",
    unsupported: "模型初审：缺少语义支持",
    uncertain: "模型初审：语义关系不确定",
    nonfactual: "模型初审：非事实话语",
    current_input: "模型初审：来自本轮用户输入",
  };
  return verdict ? labels[verdict] ?? null : null;
}

function retrievalStatusLabel(status: string): string | null {
  const labels: Record<string, string> = {
    evidence_over_budget: "完整证据组超出本次预算，已停止依据记忆作答",
    evidence_over_limit: "完整证据组超出条数上限，已停止依据记忆作答",
    evidence_unavailable: "证据选择未完成，未注入候选记忆",
    recall_failed: "记忆召回失败，未注入记忆",
  };
  return labels[status] ?? null;
}

function MemoryStatusBadge({ data }: { data: ChatResponse }) {
  const { data: liveStatus } = useMemoryStatus(data.write_event_id, data.agent_id);
  const status = liveStatus?.status ?? data.memory_status;
  if (status == null) return null;

  const memoryCount =
    liveStatus?.memory_count ?? data.extracted_memories?.length ?? 0;

  return (
    <>
      <span>·</span>
      <span className={memoryStatusTone(status)}>
        {memoryStatusLabel(status, memoryCount, liveStatus?.retracted_count ?? 0)}
      </span>
    </>
  );
}

function MetaLine({ data }: { data: ChatResponse }) {
  const retrievalIssue = data.retrieval_diagnostic
    ? retrievalStatusLabel(data.retrieval_diagnostic.status)
    : null;
  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
      <span>
        {data.used_memory
          ? `本次回答使用 ${data.recalled_memories.length} 条历史记忆证据`
          : "本次回答未使用历史记忆"}
      </span>
      <span>·</span>
      <span title="本次读写所属的 Agent 作用域">
        {agentIdLabel(data.agent_id)}
      </span>
      <span>·</span>
      <span>{data.latency_ms.total}ms</span>
      {retrievalIssue && (
        <span
          className="text-amber-700"
          title={data.retrieval_diagnostic
            ? `已选 ${data.retrieval_diagnostic.selected_count} 条，交付 ${data.retrieval_diagnostic.delivered_count} 条；证据文本估算 ${data.retrieval_diagnostic.evidence_token_count ?? "未知"}/${data.retrieval_diagnostic.evidence_budget}（${data.retrieval_diagnostic.evidence_token_count_method ?? "未计数"}）`
            : undefined}
        >
          · {retrievalIssue}
        </span>
      )}
      {data.retrieval_diagnostic?.source_preview_compressed &&
        data.retrieval_diagnostic.delivered_count > 0 && (
          <span title="已保留选中的记忆，并缩短提供给回答模型的 L0 原文节选">
            · L0 原文按预算节选
          </span>
        )}
      {(data.retrieval_diagnostic?.missing_l0_source_event_ids?.length ?? 0) > 0 && (
        <span className="text-amber-700" title="记忆登记了来源 ID，但对应 L0 原文未读取到">
          · 部分来源原文未读取到
        </span>
      )}
      {data.token_usage && (
        <>
          <span>·</span>
          <span>{data.token_usage.prompt + data.token_usage.completion} tokens</span>
        </>
      )}
      {data.citation_repair_usage && (
        <>
          <span>·</span>
          <span title={data.citation_repair_applied ? "引用校对已采用" : "引用校对结果未通过校验"}>
            引用校对 {data.citation_repair_usage.prompt + data.citation_repair_usage.completion} tokens
          </span>
        </>
      )}
      {(data.citation_repair_diagnostic?.normalized_marker_count ?? 0) > 0 && (
        <span title="只规范了可明确识别的引用标记格式，来源 ID 仍需单独校验">
          · 已规范 {data.citation_repair_diagnostic?.normalized_marker_count} 处引用格式
        </span>
      )}
      {data.citation_repair_diagnostic?.status === "partial" && (
        <span title="引用校对只解决了部分片段，仍有片段需要核对">
          · 仍有 {data.citation_repair_diagnostic.after_missing} 段待核对
        </span>
      )}
      {(data.citation_repair_diagnostic?.under_cited_after ?? 0) > 0 && (
        <span className="text-amber-700" title="模型初审认为句中部分事实仍缺少对应来源">
          · {data.citation_repair_diagnostic?.under_cited_after} 句引用不全
        </span>
      )}
      {data.citation_repair_diagnostic?.status === "timeout" && (
        <span title="引用校对超时，保留了原回答">· 引用校对超时</span>
      )}
      {data.citation_repair_diagnostic?.status === "review_over_budget" && (
        <span
          className="text-amber-700"
          title={`审阅输入估算 ${data.citation_repair_diagnostic.review_token_count ?? "未知"}/${data.citation_repair_diagnostic.review_token_budget ?? "未知"} tokens（${data.citation_repair_diagnostic.review_token_count_method ?? "未计数"}），保留原回答`}
        >
          · 引用审阅超出上下文
        </span>
      )}
      {data.citation_repair_diagnostic?.coverage_status === "incomplete" && (
        <span title="模型初审认为回答可能没有覆盖问题的全部关系，仍需核对">
          · 回答可能漏答
        </span>
      )}
      {data.citation_repair_diagnostic?.coverage_status === "uncertain" && (
        <span title="模型初审无法确认回答是否完整覆盖原问题，需要进一步核对">
          · 回答覆盖关系待核对
        </span>
      )}
      {(data.citation_repair_diagnostic?.claim_review?.filter(
        (item) => item.verdict === "unsupported",
      ).length ?? 0) > 0 && (
        <span title="模型初审提示有回答片段缺少语义支持，需要人工核对">
          · 有片段可能缺少证据支持
        </span>
      )}
      <MemoryStatusBadge data={data} />
    </div>
  );
}

function AssistantMessage({ data }: { data: ChatResponse }) {
  return (
    <div className="flex gap-3">
      <BrandIcon className="h-7 w-7 shrink-0" decorative />
      <div className="flex-1 min-w-0">
        <div className="text-[15px] leading-relaxed text-slate-800 whitespace-pre-wrap">
          {data.reply}
        </div>
        <MetaLine data={data} />
      </div>
    </div>
  );
}

function StreamingAssistantMessage({
  reply,
  meta,
}: {
  reply: string;
  meta: ChatStreamMeta | null;
}) {
  const { data: liveStatus } = useMemoryStatus(
    meta?.write_event_id ?? null,
    meta?.agent_id ?? null,
  );
  const memoryStatus = liveStatus?.status ?? meta?.memory_status;
  const memoryCount = liveStatus?.memory_count ?? 0;

  return (
    <div className="flex gap-3">
      <BrandIcon className="h-7 w-7 shrink-0 animate-pulse opacity-70" decorative />
      <div className="flex-1 min-w-0">
        <div className="text-[15px] leading-relaxed text-slate-800 whitespace-pre-wrap">
          {reply || <span className="text-slate-400">正在生成回答…</span>}
          {reply && <span className="ml-0.5 animate-pulse text-brand-500">▍</span>}
        </div>
        <div className="mt-1.5 flex items-center gap-2 text-[11px] text-slate-400">
          <span className="text-brand-600">回答生成中</span>
          {memoryStatus && (
            <>
              <span>·</span>
              <span className={memoryStatusTone(memoryStatus)}>
                {memoryStatusLabel(
                  memoryStatus,
                  memoryCount,
                  liveStatus?.retracted_count ?? 0,
                )}
              </span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function StreamingCompareCard({ state }: { state: StreamingCompareState }) {
  const { data: liveStatus } = useMemoryStatus(
    state.withMeta?.write_event_id ?? null,
    state.withMeta?.agent_id ?? null,
  );
  const memoryStatus = liveStatus?.status ?? state.withMeta?.memory_status;

  return (
    <div className="flex gap-3">
      <BrandIcon className="h-7 w-7 shrink-0 animate-pulse opacity-70" decorative />
      <div className="flex-1 min-w-0">
        <div className="text-xs text-slate-400 mb-2">
          对比回答生成中: 「{state.question}」
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-xl border border-brand-200 bg-brand-50/40 p-3">
            <div className="text-xs font-medium text-brand-600 mb-1.5">
              ✅ 记忆开启 · 生成中
            </div>
            <div className="text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
              {state.withReply || "等待首段内容…"}
              {state.withReply && <span className="animate-pulse text-brand-500">▍</span>}
            </div>
            {memoryStatus && (
              <div className={`mt-1.5 text-[11px] ${memoryStatusTone(memoryStatus)}`}>
                {memoryStatusLabel(
                  memoryStatus,
                  liveStatus?.memory_count ?? 0,
                  liveStatus?.retracted_count ?? 0,
                )}
              </div>
            )}
          </div>
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs font-medium text-slate-500 mb-1.5">
              🚫 记忆关闭 · 生成中
            </div>
            <div className="text-sm leading-relaxed text-slate-700 whitespace-pre-wrap">
              {state.withoutReply || "等待首段内容…"}
              {state.withoutReply && <span className="animate-pulse text-slate-400">▍</span>}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function CompareCard({
  question,
  withMem,
  without,
}: {
  question: string;
  withMem: ChatResponse;
  without: ChatResponse;
}) {
  return (
    <div className="flex gap-3">
      <BrandIcon className="h-7 w-7 shrink-0" decorative />
      <div className="flex-1 min-w-0">
        <div className="text-xs text-slate-400 mb-2">对比回答: 「{question}」</div>
        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-xl border border-brand-200 bg-brand-50/40 p-3">
            <div className="text-xs font-medium text-brand-600 mb-1.5">✅ 记忆开启</div>
            <div className="text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
              {withMem.reply}
            </div>
            <MetaLine data={withMem} />
          </div>
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs font-medium text-slate-400 mb-1.5">🚫 记忆关闭</div>
            <div className="text-sm leading-relaxed text-slate-500 whitespace-pre-wrap">
              {without.reply}
            </div>
            <MetaLine data={without} />
          </div>
        </div>
      </div>
    </div>
  );
}

function MemoryCaptureMessage({
  eventId,
  extractionQueued,
  agentId,
  error,
}: {
  eventId: string | null;
  extractionQueued: boolean;
  agentId: string;
  error?: string;
}) {
  const { data } = useMemoryStatus(eventId, agentId);
  const status = data?.status ?? (extractionQueued ? "pending" : "skipped");

  return (
    <div className="flex gap-3">
      <BrandIcon className="h-7 w-7 shrink-0" decorative />
      <div className="min-w-0 flex-1 rounded-xl border border-brand-100 bg-brand-50/40 p-3">
        <div className="flex items-center gap-2 text-xs font-semibold text-brand-700">
          <span>写入与抽取验收</span>
          <span className="rounded bg-white px-1.5 py-0.5 font-normal text-slate-500">
            {agentIdLabel(data?.agent_id ?? agentId)}
          </span>
        </div>
        {error ? (
          <div className="mt-1.5 text-sm text-red-500">{error}</div>
        ) : (
          <>
            <div className={`mt-1.5 text-sm ${memoryStatusTone(status)}`}>
              {memoryStatusLabel(
                status,
                data?.memory_count ?? 0,
                data?.retracted_count ?? 0,
              )}
            </div>
            {(data?.memories.length ?? 0) > 0 && (
              <div className="mt-3 space-y-2">
                {data?.memories.map((memory) => (
                  <div
                    key={memory.memory_id}
                    className="rounded-lg border border-green-200 bg-white p-2.5 text-sm"
                  >
                    <div className="mb-1 flex items-center gap-2">
                      <MemoryTypeTag type={memory.memory_type} />
                      <ConfidenceBadge value={memory.confidence} />
                    </div>
                    <div className="text-slate-700">{memory.content}</div>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function MemorySidebar({ latest }: { latest: ChatResponse | null }) {
  const { data: liveStatus } = useMemoryStatus(
    latest?.write_event_id ?? null,
    latest?.agent_id ?? null,
  );
  if (!latest) {
    return <EmptyState text="发送消息后，这里显示本轮召回的记忆与注入的 prompt" />;
  }
  const extractedMemories =
    liveStatus?.memories ?? latest.extracted_memories ?? [];
  const processingStatus = liveStatus?.status ?? latest.memory_status;
  const rejectionStatus = latest.retrieval_diagnostic?.status;
  const evidenceRejected = rejectionStatus === "evidence_over_budget" || rejectionStatus === "evidence_over_limit";
  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-500">
        当前作用域：{agentIdLabel(latest.agent_id)}
        <div className="mt-1 text-[11px] text-slate-400">
          “抽取置信度”表示模型对结构化结果的判断分，不是事实真实性概率。
        </div>
      </div>
      {evidenceRejected && latest.retrieval_diagnostic && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
          <div className="font-semibold">{retrievalStatusLabel(rejectionStatus ?? "")}</div>
          <div className="mt-1">
            已选 {latest.retrieval_diagnostic.selected_count} 条，交付 {latest.retrieval_diagnostic.delivered_count} 条
            {rejectionStatus === "evidence_over_limit" && latest.retrieval_diagnostic.requested_limit != null &&
              `；请求上限 ${latest.retrieval_diagnostic.requested_limit} 条`}
          </div>
          {rejectionStatus === "evidence_over_budget" && (
            <div className="mt-1">
              压缩后完整证据组仍需约 {latest.retrieval_diagnostic.evidence_token_count ?? "未知"} 个估算单位；
              本次预算 {latest.retrieval_diagnostic.evidence_budget}。
            </div>
          )}
          {(latest.retrieval_diagnostic.required_l0_source_event_count ?? 0) > 0 && (
            <div className="mt-1">
              L0 原文：需要 {latest.retrieval_diagnostic.required_l0_source_event_count} 条，
              读到 {latest.retrieval_diagnostic.read_l0_source_event_count ?? 0} 条，
              交付 {latest.retrieval_diagnostic.delivered_l0_source_event_count ?? 0} 条。
            </div>
          )}
        </div>
      )}
      {(latest.retrieval_diagnostic?.required_l0_source_event_count ?? 0) > 0 &&
        !evidenceRejected && (
        <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs text-slate-600">
          L0 原文：需要 {latest.retrieval_diagnostic?.required_l0_source_event_count} 条，
          读到 {latest.retrieval_diagnostic?.read_l0_source_event_count ?? 0} 条，
          交付 {latest.retrieval_diagnostic?.delivered_l0_source_event_count ?? 0} 条
          {(latest.retrieval_diagnostic?.shortened_l0_source_event_ids?.length ?? 0) > 0 && (
            <>；其中 {latest.retrieval_diagnostic?.shortened_l0_source_event_ids?.length} 条按预算节选</>
          )}
          {(latest.retrieval_diagnostic?.missing_l0_source_event_ids?.length ?? 0) > 0 && (
            <>；{latest.retrieval_diagnostic?.missing_l0_source_event_ids?.length} 条未读取到</>
          )}。
        </div>
      )}
      {processingStatus && (
        <div>
          <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">
            本轮记忆处理
          </h4>
          <div
            className={`rounded-lg border bg-white px-3 py-2 text-sm ${memoryStatusTone(processingStatus)}`}
          >
            {memoryStatusLabel(
              processingStatus,
              liveStatus?.memory_count ?? extractedMemories.length,
              liveStatus?.retracted_count ?? 0,
            )}
          </div>
        </div>
      )}
      <div>
        <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">
          本轮召回记忆 · {latest.recalled_memories.length}
        </h4>
        {latest.recalled_memories.length === 0 ? (
          <EmptyState text={evidenceRejected ? "相关证据未能完整载入" : "未召回到记忆"} />
        ) : (
          <div className="space-y-2">
            {latest.recalled_memories.map((m) => (
              <div
                key={m.memory_id}
                className="bg-white border border-slate-200 rounded-lg p-2.5 text-sm shadow-sm"
              >
                <div className="flex items-center gap-2 mb-1">
                  <MemoryTypeTag type={m.memory_type} />
                  <span className="text-[11px] text-slate-500">M:{m.id}</span>
                  {m.evidence_role && m.evidence_role !== "unknown" && (
                    <span className="text-[11px] text-slate-500">
                      {m.evidence_role === "answer" ? "答案证据" :
                        m.evidence_role === "bridge" ? "实体线索" :
                        m.evidence_role === "partial" ? "部分证据" : "相反证据"}
                    </span>
                  )}
                  <ConfidenceBadge value={m.confidence} />
                  {m.support_status === "partial" && (
                    <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] text-amber-800" title="只证明问题中的部分事实，不能证明完整主张">
                      部分支持
                    </span>
                  )}
                  {m.support_status === "contradicted" && (
                    <span className="rounded bg-rose-100 px-1.5 py-0.5 text-[11px] text-rose-800" title="这条记录与主张不一致，需要核对原文">
                      相反证据
                    </span>
                  )}
                  <span className="text-[11px] text-slate-400">
                    {m.valid_to ? "历史版本" : "记录未撤销"}
                  </span>
                  {m.fact_time_scope === "past" && (
                    <span className="text-[11px] text-slate-400">过去事实</span>
                  )}
                  {m.assertion_status === "planned" && (
                    <span className="text-[11px] text-slate-400">计划中</span>
                  )}
                  {m.assertion_status === "possible" && (
                    <span className="text-[11px] text-slate-400">尚不确定</span>
                  )}
                  {m.assertion_status === "cancelled" && (
                    <span className="text-[11px] text-slate-400">已取消</span>
                  )}
                  {m.recall_score != null && (
                    <span className="text-[11px] text-slate-400">
                      {m.recall_score.toFixed(3)}
                    </span>
                  )}
                </div>
                <div className="text-slate-700">{m.content}</div>
                {m.source_spans && m.source_spans.length > 0 && (
                  <div className="mt-2 space-y-1 text-xs text-slate-600">
                    {m.source_spans.map((span, index) => (
                      <div key={`${span.event_id}:${index}`} className="rounded bg-slate-50 p-2">
                        <div className="break-all text-slate-500">
                          原文区间 {span.event_id} · {span.field}[{span.start}:{span.end}]
                          {span.match === "source_link" && " · 仅关联来源"}
                          {span.match === "lexical_overlap" && " · 词面定位，仍需核对语义"}
                        </div>
                        <div className="mt-1 whitespace-pre-wrap break-words">{span.quote}</div>
                      </div>
                    ))}
                  </div>
                )}
                {m.source_events?.length > 0 && (
                  <div className="mt-2 space-y-2 border-t border-slate-100 pt-2">
                    <div className="text-xs font-semibold text-slate-500">存储的完整 L0 原文（可能多于模型可见节选）</div>
                    {m.source_events.map((event) => (
                      <div key={event.event_id} className="rounded bg-slate-50 p-2 text-xs">
                        <div className="break-all text-slate-500">{event.event_id}</div>
                        <div className="text-slate-500">
                          {event.event_type}
                          {typeof event.content.role === "string" && ` · ${event.content.role}`}
                          {` · ${event.created_at}`}
                        </div>
                        <div className="mt-1 whitespace-pre-wrap break-words text-slate-700">
                          {typeof event.content.text === "string"
                            ? event.content.text
                            : JSON.stringify(event.content, null, 2)}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {(latest.retrieval_diagnostic?.selection_requirements?.length ?? 0) > 0 &&
        (latest.retrieval_diagnostic?.delivered_count ?? 0) > 0 && (
        <details className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
          <summary className="cursor-pointer font-semibold text-slate-600">证据覆盖关系</summary>
          <div className="mt-2 space-y-1 text-slate-600">
            {latest.retrieval_diagnostic?.selection_requirements?.map((item, index) => (
              <div key={index}>
                {item.need} · 答案 {item.answer_ids.map((id) => `M:${id}`).join(", ") || "无"}
                {item.bridge_ids.length > 0 && ` · 定位 ${item.bridge_ids.map((id) => `M:${id}`).join(", ")}`}
              </div>
            ))}
          </div>
        </details>
      )}
      {latest.answer_citations && latest.answer_citations.length > 0 && (
        <details className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
          <summary className="cursor-pointer font-semibold text-slate-600">
            回答片段来源 · {latest.answer_citations.length}
          </summary>
          <p className="mt-2 text-slate-500">逐项显示来源指针和语义初审；有效引用 ID 不等于整句获证实。</p>
          {latest.citation_repair_diagnostic?.coverage_status === "incomplete" && (
            <p className="mt-2 text-amber-700">
              模型初审提示回答可能漏答：
              {latest.citation_repair_diagnostic.coverage_missing?.join("；") || "请核对原问题与回答。"}
            </p>
          )}
          {latest.citation_repair_diagnostic?.coverage_status === "uncertain" && (
            <p className="mt-2 text-amber-700">模型初审无法确认回答是否完整覆盖原问题，请核对问题与证据。</p>
          )}
          <div className="mt-2 space-y-2">
            {latest.answer_citations.map((citation, index) => (
              <div key={index} className="border-t border-slate-100 pt-2">
                <div className="text-slate-700">{citation.claim}</div>
                <div className="mt-1 text-slate-500">
                  {citationStatusLabel(citation.status)}
                  {citation.classification_basis === "model_review" && "（模型初审）"}
                  {claimSupportLabel(citation.claim_support_verdict) && ` · ${claimSupportLabel(citation.claim_support_verdict)}`}
                  {citation.memory_ids.length > 0 && ` · ${citation.memory_ids.map((id) => `M:${id}`).join(", ")}`}
                  {citation.current_input_quote && ` · 本轮原话：${citation.current_input_quote}`}
                  {(citation.missing_support_memory_ids?.length ?? 0) > 0 &&
                    ` · 待补来源 ${citation.missing_support_memory_ids?.map((id) => `M:${id}`).join(", ")}`}
                  {(citation.invalid_citation_markers?.length ?? 0) > 0 &&
                    ` · 格式错误 ${citation.invalid_citation_markers?.join("、")}`}
                  {(citation.unread_source_event_ids?.length ?? 0) > 0 && " · L0 来源未读取到"}
                  {(citation.not_visible_source_event_ids?.length ?? 0) > 0 && " · L0 原文未提供给回答模型"}
                </div>
              </div>
            ))}
          </div>
        </details>
      )}

      {latest.injected_prompt_preview && (
        <div>
          <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">
            实际注入回答模型的证据（节选会标明）
          </h4>
          <pre className="bg-slate-900 text-slate-100 text-xs rounded-lg p-3 whitespace-pre-wrap overflow-auto max-h-64">
            {latest.injected_prompt_preview}
          </pre>
        </div>
      )}

      {extractedMemories.length > 0 && (
        <div>
          <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">
            本轮新抽取记忆 · {extractedMemories.length}
          </h4>
          <div className="space-y-2">
            {extractedMemories.map((m) => (
              <div
                key={m.memory_id}
                className="border border-green-200 bg-green-50 rounded-lg p-2.5 text-sm"
              >
                <div className="flex items-center gap-2 mb-1">
                  <MemoryTypeTag type={m.memory_type} />
                  <ConfidenceBadge value={m.confidence} />
                </div>
                <div className="text-slate-700">{m.content}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default function ChatPage() {
  const {
    tenantId,
    userId,
    apiKey,
    connectionStatus,
    setConnectionStatus,
  } = useSession();
  const [agentId, setAgentId] = useState(DEFAULT_AGENT_ID);
  const hasValidAgentId = /^[^\s:]{1,128}$/.test(agentId);
  const storageKey = hasValidAgentId
    ? chatHistoryStorageKey(tenantId, userId, agentId)
    : null;
  const initialStoredChat = useRef(readStoredChat(storageKey));
  const [sessionId, setSessionId] = useState(
    () => initialStoredChat.current?.sessionId ?? createSessionId(),
  );
  const [messages, setMessages] = useState<Msg[]>(
    () => initialStoredChat.current?.messages ?? [],
  );
  const [input, setInput] = useState("");
  const [interactionMode, setInteractionMode] =
    useState<InteractionMode>("chat");
  const [answerMode, setAnswerMode] = useState<AnswerMode>("memory");
  const [isStreaming, setIsStreaming] = useState(false);
  const [isSubmittingMemory, setIsSubmittingMemory] = useState(false);
  const [streamingReply, setStreamingReply] = useState("");
  const [streamingMeta, setStreamingMeta] = useState<ChatStreamMeta | null>(null);
  const [streamingComparison, setStreamingComparison] =
    useState<StreamingCompareState | null>(null);
  const [latest, setLatest] = useState<ChatResponse | null>(
    () => initialStoredChat.current?.latest ?? null,
  );
  const [memoryPanelOpen, setMemoryPanelOpen] = useState(() => {
    const savedPreference = window.localStorage.getItem(MEMORY_PANEL_STORAGE_KEY);
    if (savedPreference !== null) return savedPreference === "true";
    return window.matchMedia("(min-width: 1024px)").matches;
  });
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const activeStorageKey = useRef(storageKey);
  const skipNextPersist = useRef(false);
  const { data: tenants } = useTenants();
  const isBusy = isStreaming || isSubmittingMemory;

  // 是否已选定有效接入身份 (tenant 命中已开通租户 且 已有 user)
  const hasIdentity =
    !!tenantId &&
    !!userId &&
    !!apiKey &&
    connectionStatus !== "auth_error" &&
    !!tenants?.some((t) => t.tenant_id === tenantId);

  useEffect(() => {
    window.localStorage.setItem(MEMORY_PANEL_STORAGE_KEY, String(memoryPanelOpen));
    if (!memoryPanelOpen) return;

    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMemoryPanelOpen(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [memoryPanelOpen]);

  useEffect(() => {
    if (activeStorageKey.current === storageKey) return;
    activeStorageKey.current = storageKey;
    skipNextPersist.current = true;
    const stored = readStoredChat(storageKey);
    setMessages(stored?.messages ?? []);
    setLatest(stored?.latest ?? null);
    setSessionId(stored?.sessionId ?? createSessionId());
  }, [storageKey]);

  useEffect(() => {
    if (!storageKey || activeStorageKey.current !== storageKey) return;
    if (skipNextPersist.current) {
      skipNextPersist.current = false;
      return;
    }
    writeStoredChat(storageKey, messages, latest, sessionId);
  }, [latest, messages, sessionId, storageKey]);

  useEffect(() => {
    return () => streamAbortRef.current?.abort();
  }, []);

  useEffect(() => {
    const element = inputRef.current;
    if (!element) return;

    element.style.height = "64px";
    const nextHeight = Math.min(Math.max(element.scrollHeight, 64), 160);
    element.style.height = `${nextHeight}px`;
    element.style.overflowY = element.scrollHeight > 160 ? "auto" : "hidden";
  }, [input]);

  useEffect(() => {
    if (!isStreaming) return;
    const frame = window.requestAnimationFrame(() => {
      listRef.current?.scrollTo({ top: listRef.current.scrollHeight });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [
    isStreaming,
    streamingReply,
    streamingComparison?.withReply,
    streamingComparison?.withoutReply,
  ]);

  const scrollDown = () =>
    setTimeout(() => {
      listRef.current?.scrollTo({ top: listRef.current.scrollHeight });
    }, 50);

  function startNewSession() {
    if (isBusy) return;
    setSessionId(createSessionId());
    setMessages([]);
    setLatest(null);
  }

  async function send() {
    const q = input.trim();
    if (
      !q ||
      isBusy ||
      streamAbortRef.current ||
      !hasIdentity ||
      !hasValidAgentId
    ) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    scrollDown();

    if (interactionMode === "memory") {
      setIsSubmittingMemory(true);
      try {
        const result = await writeMemory(
          tenantId,
          userId,
          q,
          agentId,
          sessionId,
        );
        setMessages((m) => [
          ...m,
          {
            role: "memory",
            eventId: result.event_id,
            extractionQueued: result.extraction_queued,
            agentId: result.agent_id,
          },
        ]);
        setLatest(null);
        setConnectionStatus("connected");
      } catch (error) {
        if (isAuthenticationError(error)) setConnectionStatus("auth_error");
        setMessages((m) => [
          ...m,
          {
            role: "memory",
            eventId: null,
            extractionQueued: false,
            agentId,
            error: `⚠️ ${extractErrorMessage(error)}`,
          },
        ]);
      } finally {
        setIsSubmittingMemory(false);
        scrollDown();
      }
      return;
    }

    let activeController: AbortController | null = null;
    const streamState: { meta: ChatStreamMeta | null } = { meta: null };
    try {
      activeController = new AbortController();
      streamAbortRef.current = activeController;
      setIsStreaming(true);
      setStreamingReply("");
      setStreamingMeta(null);
      setStreamingComparison(null);

      if (answerMode === "compare") {
        setStreamingComparison({
          question: q,
          withReply: "",
          withoutReply: "",
          withMeta: null,
        });
        const [withMem, without] = await Promise.all([
          streamChat(
            {
              tenantId,
              userId,
              message: q,
              agentId,
              sessionId,
              useMemory: true,
            },
            {
              onMeta: (meta) => {
                streamState.meta = meta;
                setStreamingComparison((state) =>
                  state ? { ...state, withMeta: meta } : state,
                );
              },
              onDelta: (text) =>
                setStreamingComparison((state) =>
                  state
                    ? { ...state, withReply: state.withReply + text }
                    : state,
                ),
            },
            activeController.signal,
          ),
          streamChat(
            {
              tenantId,
              userId,
              message: q,
              agentId,
              sessionId,
              useMemory: false,
              writeBack: false,
            },
            {
              onMeta: () => undefined,
              onDelta: (text) =>
                setStreamingComparison((state) =>
                  state
                    ? { ...state, withoutReply: state.withoutReply + text }
                    : state,
                ),
            },
            activeController.signal,
          ),
        ]);
        setMessages((m) => [...m, { role: "compare", question: q, withMem, without }]);
        setLatest(withMem);
        setConnectionStatus("connected");
      } else {
        const data = await streamChat({
          tenantId,
          userId,
          message: q,
          agentId,
          sessionId,
          useMemory: answerMode === "memory",
        }, {
          onMeta: (meta) => {
            streamState.meta = meta;
            setStreamingMeta(meta);
          },
          onDelta: (text) => setStreamingReply((reply) => reply + text),
        }, activeController.signal);
        setMessages((m) => [...m, { role: "assistant", data }]);
        setLatest(data);
        setConnectionStatus("connected");
      }
    } catch (e) {
      if (activeController?.signal.aborted) return;
      if (isAuthenticationError(e)) setConnectionStatus("auth_error");
      const observedMeta = streamState.meta;
      const errorData: ChatResponse = {
        reply: `⚠️ ${extractErrorMessage(e)}`,
        agent_id: observedMeta?.agent_id ?? agentId,
        used_memory: observedMeta?.used_memory ?? false,
        recalled_memories: observedMeta?.recalled_memories ?? [],
        injected_prompt_preview: observedMeta?.injected_prompt_preview ?? "",
        write_event_id: observedMeta?.write_event_id ?? null,
        extracted_memories: null,
        extraction_queued: observedMeta?.extraction_queued ?? false,
        memory_status: observedMeta?.memory_status ?? null,
        latency_ms: {
          recall: observedMeta?.latency_ms.recall ?? 0,
          llm: 0,
          total: 0,
        },
        token_usage: null,
      };
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          data: errorData,
        },
      ]);
      if (observedMeta?.write_event_id) setLatest(errorData);
    } finally {
      if (!activeController?.signal.aborted) {
        setIsStreaming(false);
        setStreamingReply("");
        setStreamingMeta(null);
        setStreamingComparison(null);
      }
      if (streamAbortRef.current === activeController) {
        streamAbortRef.current = null;
      }
    }
    scrollDown();
  }

  return (
    <div className="flex h-full">
      <div className="flex-1 flex flex-col min-w-0">
        {/* 顶部栏 */}
        <header className="h-14 shrink-0 border-b border-amber-100/70 bg-[#fdfbf7]/80 px-3 backdrop-blur flex items-center gap-2 sm:gap-4 sm:px-6">
          <BrandIcon className="h-8 w-8 shrink-0" />
          <h1 className="hidden shrink-0 text-base font-bold text-slate-800 sm:block">Mnemos 对话助手</h1>
          <button
            type="button"
            onClick={() => setMemoryPanelOpen((open) => !open)}
            aria-controls="memory-inspector"
            aria-expanded={memoryPanelOpen}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              memoryPanelOpen
                ? "border-brand-200 bg-brand-50 text-brand-700"
                : "border-slate-200 bg-white text-slate-600 hover:border-brand-200 hover:text-brand-600"
            }`}
          >
            <svg viewBox="0 0 24 24" fill="none" className="h-4 w-4" aria-hidden="true">
              <path d="M4 5h16v14H4zM15 5v14" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" />
            </svg>
            <span className="hidden sm:inline">记忆透视</span>
            {latest && (
              <span className="min-w-5 rounded-full bg-brand-100 px-1.5 py-0.5 text-center text-[10px] text-brand-700">
                {latest.recalled_memories.length}
              </span>
            )}
            <svg
              viewBox="0 0 20 20"
              fill="none"
              className={`h-3.5 w-3.5 transition-transform ${memoryPanelOpen ? "rotate-180" : ""}`}
              aria-hidden="true"
            >
              <path d="m7.5 5 5 5-5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
          <div className="ml-auto min-w-0">
            <IdentityBar />
          </div>
        </header>

        {/* 消息区: 居中窄列 */}
        <div ref={listRef} className="flex-1 overflow-auto">
          <div className="max-w-3xl mx-auto px-6 py-8 space-y-6">
            {messages.length === 0 && (
              <div className="pt-20 text-center space-y-3">
                <BrandIcon className="h-12 w-12 mx-auto" />
                <div className="text-slate-400 text-sm">
                  试试说：「我叫小明，喜欢喝拿铁」，再问「我喜欢喝什么？」
                </div>
              </div>
            )}
            {messages.map((msg, i) => {
              if (msg.role === "user") {
                return (
                  <div key={i} className="flex justify-end">
                    <div className="bg-slate-100 text-slate-800 rounded-2xl px-4 py-2 text-[15px] max-w-[80%]">
                      {msg.text}
                    </div>
                  </div>
                );
              }
              if (msg.role === "assistant") {
                return <AssistantMessage key={i} data={msg.data} />;
              }
              if (msg.role === "memory") {
                return (
                  <MemoryCaptureMessage
                    key={i}
                    eventId={msg.eventId}
                    extractionQueued={msg.extractionQueued}
                    agentId={msg.agentId}
                    error={msg.error}
                  />
                );
              }
              return (
                <CompareCard
                  key={i}
                  question={msg.question}
                  withMem={msg.withMem}
                  without={msg.without}
                />
              );
            })}
            {isSubmittingMemory && (
              <div className="flex gap-3 text-sm text-amber-600">
                <BrandIcon className="h-7 w-7 shrink-0 animate-pulse opacity-70" decorative />
                <div className="pt-1">正在提交记忆原文…</div>
              </div>
            )}
            {isStreaming && streamingComparison && (
              <StreamingCompareCard state={streamingComparison} />
            )}
            {isStreaming && !streamingComparison && (
              <StreamingAssistantMessage reply={streamingReply} meta={streamingMeta} />
            )}
          </div>
        </div>

        {/* 底部悬浮输入框 */}
        <div className="shrink-0 px-6 pb-5 pt-2 bg-gradient-to-t from-[#faf6f0] to-transparent">
          <div className="max-w-3xl mx-auto">
            <div className="rounded-2xl border border-slate-200 bg-white shadow-sm focus-within:border-brand-400 focus-within:ring-2 focus-within:ring-brand-100 transition">
              <textarea
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    send();
                  }
                }}
                rows={2}
                disabled={!hasIdentity}
                placeholder={
                  hasIdentity
                    ? interactionMode === "memory"
                      ? "输入需要写入并抽取的原始资料…"
                      : `以 ${tenantId}/${userId} 身份发消息…`
                    : "请先在右上角完成接入配置…"
                }
                className="block min-h-16 max-h-40 w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[15px] leading-6 focus:outline-none disabled:cursor-not-allowed"
              />
              <div className="flex flex-wrap items-center gap-3 px-4 pb-3.5 pt-1">
                <div
                  role="radiogroup"
                  aria-label="交互模式"
                  className="flex max-w-full items-center overflow-x-auto rounded-lg bg-slate-100 p-0.5"
                >
                  {INTERACTION_MODES.map((mode) => {
                    const selected = interactionMode === mode.value;
                    return (
                      <button
                        key={mode.value}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        title={mode.title}
                        onClick={() => setInteractionMode(mode.value)}
                        className={`rounded-md px-2.5 py-1 text-xs transition ${
                          selected
                            ? "bg-white font-medium text-brand-700 shadow-sm"
                            : "text-slate-500 hover:text-slate-700"
                        }`}
                      >
                        {mode.label}
                      </button>
                    );
                  })}
                </div>
                {interactionMode === "chat" && (
                  <div
                    role="radiogroup"
                    aria-label="回答模式"
                    className="flex max-w-full items-center overflow-x-auto rounded-lg bg-slate-100 p-0.5"
                  >
                    {ANSWER_MODES.map((mode) => {
                      const selected = answerMode === mode.value;
                      return (
                        <button
                          key={mode.value}
                          type="button"
                          role="radio"
                          aria-checked={selected}
                          title={mode.title}
                          onClick={() => setAnswerMode(mode.value)}
                          className={`rounded-md px-2.5 py-1 text-xs transition ${
                            selected
                              ? "bg-white font-medium text-brand-700 shadow-sm"
                              : "text-slate-500 hover:text-slate-700"
                          }`}
                        >
                          {mode.label}
                        </button>
                      );
                    })}
                  </div>
                )}
                <button
                  onClick={send}
                  disabled={
                    isBusy ||
                    !input.trim() ||
                    !hasIdentity ||
                    !hasValidAgentId
                  }
                  className="ml-auto w-8 h-8 flex items-center justify-center bg-brand-500 text-white rounded-lg hover:bg-brand-600 disabled:opacity-40 transition"
                  title="发送 (Enter)"
                >
                  ↑
                </button>
              </div>
            </div>
            <div className="text-center text-[11px] text-slate-400 mt-2">
              {interactionMode === "memory"
                ? "只调用 write 并展示异步抽取结果，不调用聊天模型"
                : "模拟真实 Agent 对话 · Enter 发送，Shift+Enter 换行"}
            </div>
            <details className="mt-2 rounded-lg border border-slate-200/80 bg-white/70 px-3 py-2 text-xs text-slate-500">
              <summary className="cursor-pointer select-none font-medium text-slate-600">
                高级验收设置
              </summary>
              <div className="mt-3 flex flex-wrap items-end gap-3">
                <label className="flex min-w-52 flex-1 flex-col gap-1">
                  <span>Agent ID（接入应用通常自动绑定）</span>
                  <input
                    value={agentId}
                    onChange={(event) => setAgentId(event.target.value.trim())}
                    maxLength={128}
                    aria-label="Agent ID"
                    className={`h-8 rounded-lg border bg-white px-2.5 outline-none ${
                      hasValidAgentId
                        ? "border-slate-200 focus:border-brand-400"
                        : "border-red-300 text-red-600"
                    }`}
                  />
                </label>
                <div className="min-w-52 flex-1">
                  <div className="mb-1">Session ID（当前对话自动生成）</div>
                  <code className="block truncate rounded-lg bg-slate-100 px-2.5 py-2 text-[11px] text-slate-600">
                    {sessionId}
                  </code>
                </div>
                <button
                  type="button"
                  onClick={startNewSession}
                  disabled={isBusy}
                  className="h-8 rounded-lg border border-slate-200 bg-white px-3 font-medium text-slate-600 hover:border-brand-300 hover:text-brand-700 disabled:opacity-40"
                >
                  新建会话
                </button>
              </div>
              <p className="mt-2 text-[11px] text-slate-400">
                更换 Agent ID 用于验证跨 Agent 隔离；新建会话会清空短期上下文，同一 Agent 的长期记忆仍可跨会话召回。
              </p>
            </details>
          </div>
        </div>
      </div>

      {memoryPanelOpen && (
        <button
          type="button"
          aria-label="关闭记忆透视"
          onClick={() => setMemoryPanelOpen(false)}
          className="fixed inset-0 z-30 bg-slate-900/20 backdrop-blur-[1px] lg:hidden"
        />
      )}

      {/* 右侧记忆透视抽屉：桌面端推拉，窄屏端覆盖。 */}
      <aside
        id="memory-inspector"
        aria-hidden={!memoryPanelOpen}
        className={`fixed inset-y-0 right-0 z-40 w-[min(24rem,calc(100vw-1rem))] shrink-0 overflow-hidden border-l border-amber-100/70 bg-[#faf6f0]/95 p-5 shadow-xl backdrop-blur transition-transform duration-300 ease-out lg:static lg:z-auto lg:bg-[#faf6f0]/70 lg:shadow-none lg:transition-[width,padding,border-color] ${
          memoryPanelOpen
            ? "translate-x-0 lg:w-96 lg:p-5"
            : "translate-x-full lg:w-0 lg:translate-x-0 lg:border-transparent lg:p-0"
        }`}
      >
        <div className="flex h-full min-w-0 flex-col lg:w-[21.5rem]">
          <div className="mb-4 flex shrink-0 items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-700">记忆透视</h3>
              <p className="mt-0.5 text-[11px] text-slate-400">查看本轮召回、注入与抽取过程</p>
            </div>
            <button
              type="button"
              onClick={() => setMemoryPanelOpen(false)}
              className="flex h-8 w-8 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white hover:text-slate-700"
              aria-label="收起记忆透视"
              title="收起记忆透视"
            >
              <svg viewBox="0 0 20 20" fill="none" className="h-4 w-4" aria-hidden="true">
                <path d="m12.5 5-5 5 5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-auto pr-1">
            <MemorySidebar latest={latest} />
          </div>
        </div>
      </aside>
    </div>
  );
}
