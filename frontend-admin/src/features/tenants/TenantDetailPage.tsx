import { useState } from "react";
import { Link, useParams } from "react-router-dom";

import { useStats, useTenantDetail, useUpdateTenant, useUsers } from "@/api/hooks";
import { Card, EmptyState, Spinner, StatTile, StatusPill } from "@/components/common";
import MemoryPage from "@/features/memory/MemoryPage";

function UserPicker({
  tenantId,
  userId,
  onSelect,
}: {
  tenantId: string;
  userId: string | null;
  onSelect: (u: string) => void;
}) {
  const { data, isLoading } = useUsers(tenantId);
  if (isLoading) return <Spinner />;
  if (!data || data.length === 0)
    return <EmptyState text="该系统下暂无用户 (尚无记忆数据)" />;

  return (
    <div className="flex flex-wrap gap-2">
      {data.map((u) => (
        <button
          key={u.user_id}
          onClick={() => onSelect(u.user_id)}
          className={`px-3 py-1.5 rounded-lg text-sm border ${
            userId === u.user_id
              ? "bg-brand-500 text-white border-brand-500"
              : "bg-white text-slate-600 border-slate-200 hover:border-brand-300"
          }`}
        >
          {u.user_id}
          <span className={userId === u.user_id ? "text-brand-100" : "text-slate-400"}>
            {" "}
            ({u.memory_count})
          </span>
        </button>
      ))}
    </div>
  );
}

function TenantHeader({ tenantId }: { tenantId: string }) {
  const { data } = useTenantDetail(tenantId);
  const { data: stats } = useStats(tenantId);
  const updateTenant = useUpdateTenant();
  const [showKey, setShowKey] = useState(false);

  if (!data) return <Spinner />;

  const tenant = data; // 捕获窄化后的值, 供下方闭包使用 (闭包内 TS 不会保留窄化)

  function toggleStatus() {
    updateTenant.mutate({
      tenantId,
      body: { status: tenant.status === "active" ? "disabled" : "active" },
    });
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-xl font-bold text-slate-800">{data.name}</h2>
            <StatusPill status={data.status === "active" ? "valid" : "invalid"} />
          </div>
          <div className="text-xs text-slate-400 mt-0.5">{data.tenant_id}</div>
        </div>
        <button
          onClick={toggleStatus}
          className={`px-3 py-1.5 rounded-lg text-sm border ${
            data.status === "active"
              ? "border-red-200 text-red-600 hover:bg-red-50"
              : "border-green-200 text-green-600 hover:bg-green-50"
          }`}
        >
          {data.status === "active" ? "禁用此系统" : "启用此系统"}
        </button>
      </div>

      {data.description && <p className="text-sm text-slate-500">{data.description}</p>}

      <div className="flex items-center gap-2 text-xs">
        <span className="text-slate-400">接入密钥:</span>
        <code className="bg-slate-100 px-2 py-0.5 rounded">
          {showKey ? data.api_key : "•".repeat(24)}
        </code>
        <button
          onClick={() => setShowKey((v) => !v)}
          className="text-brand-600 hover:text-brand-700"
        >
          {showKey ? "隐藏" : "显示"}
        </button>
      </div>

      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatTile label="记忆总数" value={stats.memories.total} />
          <StatTile label="生效中" value={stats.memories.valid} />
          <StatTile
            label="已失效"
            value={stats.memories.invalid}
            hint={`冲突率 ${(stats.memories.conflict_rate * 100).toFixed(1)}%`}
          />
          <StatTile label="反馈总数" value={stats.feedback.total} />
        </div>
      )}
    </div>
  );
}

export default function TenantDetailPage() {
  const { tenantId } = useParams<{ tenantId: string }>();
  const [userId, setUserId] = useState<string | null>(null);

  if (!tenantId) return <EmptyState text="缺少租户参数" />;

  return (
    <div className="p-6 space-y-5">
      <div className="text-sm text-slate-400">
        <Link to="/" className="hover:text-brand-600">
          接入系统
        </Link>
        {" › "}
        <span className="text-slate-600">{tenantId}</span>
        {userId && (
          <>
            {" › "}
            <span className="text-slate-600">{userId}</span>
          </>
        )}
      </div>

      <TenantHeader tenantId={tenantId} />

      <Card title="用户 (按用户筛选查看记忆)">
        <UserPicker tenantId={tenantId} userId={userId} onSelect={setUserId} />
      </Card>

      {userId ? (
        <MemoryPage tenantId={tenantId} userId={userId} />
      ) : (
        <EmptyState text="选择一个用户查看其记忆治理详情" />
      )}
    </div>
  );
}
