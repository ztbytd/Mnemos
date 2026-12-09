import { useState } from "react";

import { useMemories, type MemoryFilters } from "@/api/hooks";
import type { MemoryListItem } from "@/api/types";
import {
  ConfidenceBadge,
  EmptyState,
  MemoryTypeTag,
  Spinner,
  StatusPill,
} from "@/components/common";

import MemoryDetailDrawer from "./MemoryDetailDrawer";

const PAGE_SIZE = 20;

const STATUS_OPTIONS = [
  { value: "all", label: "全部" },
  { value: "valid", label: "生效中" },
  { value: "invalid", label: "已失效" },
];
const TYPE_OPTIONS = ["", "fact", "preference", "event", "profile", "goal"];

function agentIdLabel(agentId: string): string {
  return agentId;
}

// 记忆治理: 由路由参数 (tenantId/userId) 驱动, 而非全局身份 —— 运营方
// 在"查看筛选"某个接入系统下某个用户的记忆, 不代表"扮演"该用户。
export default function MemoryPage({
  tenantId,
  userId,
}: {
  tenantId: string;
  userId: string;
}) {
  const [status, setStatus] = useState("all");
  const [memoryType, setMemoryType] = useState("");
  const [agentId, setAgentId] = useState("");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<MemoryListItem | null>(null);
  const normalizedAgentId = agentId.trim();
  const agentIdFilter =
    /^[^\s:][^:\r\n]{0,127}$/.test(normalizedAgentId)
      ? normalizedAgentId
      : undefined;

  const filters: MemoryFilters = {
    status,
    agent_id: agentIdFilter,
    memory_type: memoryType || undefined,
    q: q || undefined,
    limit: PAGE_SIZE,
    offset: page * PAGE_SIZE,
  };
  const { data, isLoading, isError } = useMemories(tenantId, userId, filters);

  const totalPages = data ? Math.ceil(data.total / PAGE_SIZE) : 0;

  const selectCls =
    "px-2 py-1.5 text-sm border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-brand-100";

  return (
    <div className="space-y-4">
      <h3 className="text-lg font-semibold text-slate-800">记忆治理</h3>

      {/* FilterBar */}
      <div className="flex flex-wrap items-center gap-2">
        <select
          value={status}
          onChange={(e) => {
            setStatus(e.target.value);
            setPage(0);
          }}
          className={selectCls}
        >
          {STATUS_OPTIONS.map((o) => (
            <option key={o.value} value={o.value}>
              状态: {o.label}
            </option>
          ))}
        </select>
        <select
          value={memoryType}
          onChange={(e) => {
            setMemoryType(e.target.value);
            setPage(0);
          }}
          className={selectCls}
        >
          {TYPE_OPTIONS.map((t) => (
            <option key={t} value={t}>
              {t === "" ? "全部类型" : t}
            </option>
          ))}
        </select>
        <input
          value={agentId}
          onChange={(e) => {
            setAgentId(e.target.value);
            setPage(0);
          }}
          placeholder="按 Agent ID 筛选"
          className={`min-w-[220px] ${selectCls}`}
        />
        <input
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setPage(0);
          }}
          placeholder="搜索内容..."
          className={`flex-1 min-w-[160px] ${selectCls}`}
        />
      </div>

      {/* Table */}
      <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        {isLoading ? (
          <Spinner />
        ) : isError ? (
          <div className="p-4">
            <EmptyState text="加载失败 (后端未启动或数据库未连接?)" />
          </div>
        ) : !data || data.items.length === 0 ? (
          <div className="p-4">
            <EmptyState text="该用户暂无记忆" />
          </div>
        ) : (
          <>
          <div className="divide-y divide-slate-100 xl:hidden">
            {data.items.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setSelected(m)}
                className="block w-full px-4 py-4 text-left hover:bg-brand-50/40 focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand-500"
              >
                <div className="flex items-start justify-between gap-3">
                  <p className={`min-w-0 flex-1 break-words text-sm leading-6 ${
                    m.status === "invalid" ? "line-through text-slate-600" : "text-slate-800"
                  }`}>
                    {m.content}
                  </p>
                  <StatusPill status={m.status} />
                </div>
                <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-slate-600">
                  <MemoryTypeTag type={m.memory_type} />
                  <ConfidenceBadge value={m.confidence} />
                  <span className="break-all">Agent: {agentIdLabel(m.agent_id)}</span>
                  <span>生效 {new Date(m.valid_from).toLocaleDateString()}</span>
                  {m.has_feedback && <span className="font-medium text-amber-700">🚩 已反馈</span>}
                </div>
              </button>
            ))}
          </div>
          <div className="hidden overflow-x-auto xl:block">
          <table className="w-full min-w-[900px] text-sm">
            <thead className="bg-slate-50 text-slate-500 text-xs">
              <tr>
                <th className="w-1/3 text-left px-4 py-2 font-medium">内容</th>
                <th className="text-left px-3 py-2 font-medium w-20">类型</th>
                <th className="text-left px-3 py-2 font-medium w-28">Agent</th>
                <th className="text-left px-3 py-2 font-medium w-28">抽取置信度</th>
                <th className="text-left px-3 py-2 font-medium w-24">状态</th>
                <th className="text-left px-3 py-2 font-medium w-36">生效时间</th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((m) => (
                <tr
                  key={m.id}
                  onClick={() => setSelected(m)}
                  className="border-t border-slate-100 hover:bg-brand-50/40 cursor-pointer"
                >
                  <td className="px-4 py-2.5">
                    <span
                      className={
                        m.status === "invalid"
                          ? "line-through text-slate-400"
                          : "text-slate-700"
                      }
                    >
                      {m.content}
                    </span>
                    {m.has_feedback && (
                      <span className="ml-2 text-[10px] text-amber-600">🚩已反馈</span>
                    )}
                  </td>
                  <td className="px-3 py-2.5">
                    <MemoryTypeTag type={m.memory_type} />
                  </td>
                  <td className="px-3 py-2.5 text-xs text-slate-500">
                    {agentIdLabel(m.agent_id)}
                  </td>
                  <td className="px-3 py-2.5">
                    <ConfidenceBadge value={m.confidence} />
                  </td>
                  <td className="px-3 py-2.5">
                    <StatusPill status={m.status} />
                  </td>
                  <td className="px-3 py-2.5 text-xs text-slate-400">
                    {new Date(m.valid_from).toLocaleDateString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
          </>
        )}
      </div>

      {/* 分页 */}
      {data && data.total > 0 && (
        <div className="flex items-center justify-between text-sm text-slate-500">
          <span>
            共 {data.total} 条 · 第 {page + 1}/{totalPages} 页
          </span>
          <div className="flex gap-2">
            <button
              disabled={page === 0}
              onClick={() => setPage((p) => p - 1)}
              className="px-3 py-1 border border-slate-200 rounded disabled:opacity-40"
            >
              上一页
            </button>
            <button
              disabled={page >= totalPages - 1}
              onClick={() => setPage((p) => p + 1)}
              className="px-3 py-1 border border-slate-200 rounded disabled:opacity-40"
            >
              下一页
            </button>
          </div>
        </div>
      )}

      <MemoryDetailDrawer memory={selected} onClose={() => setSelected(null)} />
    </div>
  );
}
