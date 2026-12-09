import { useState } from "react";
import { useNavigate } from "react-router-dom";

import { useTenants } from "@/api/hooks";
import ConnectionError from "@/components/ConnectionError";
import { EmptyState, Spinner, StatusPill } from "@/components/common";

import CreateTenantDialog from "./CreateTenantDialog";

// 运营后台首页: 俯瞰所有接入系统 (租户)
export default function TenantListPage() {
  const { data, isLoading, isError, refetch } = useTenants();
  const [creating, setCreating] = useState(false);
  const navigate = useNavigate();

  return (
    <div className="p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-slate-800">接入系统 (租户)</h2>
          <p className="text-sm text-slate-400 mt-1">
            每个接入系统对应一个租户, 记忆按 租户+用户 双层隔离
          </p>
        </div>
        <button
          onClick={() => setCreating(true)}
          className="px-4 py-2 bg-brand-500 text-white rounded-lg text-sm hover:bg-brand-600"
        >
          ＋ 开通新接入系统
        </button>
      </div>

      {isLoading ? (
        <Spinner />
      ) : isError || !data ? (
        <ConnectionError onRetry={() => refetch()} />
      ) : data.length === 0 ? (
        <EmptyState text="暂无接入系统, 点击右上角开通一个" />
      ) : (
        <div className="grid gap-4 xl:grid-cols-2 2xl:grid-cols-3">
          {data.map((t) => (
            <button
              key={t.tenant_id}
              onClick={() => navigate(`/tenants/${t.tenant_id}`)}
              className="text-left bg-white rounded-xl border border-slate-200 shadow-sm p-4 hover:border-brand-300 hover:shadow-md transition-all"
            >
              <div className="mb-2 flex flex-wrap items-start justify-between gap-2">
                <span className="min-w-0 flex-1 font-semibold text-slate-800">{t.name}</span>
                <StatusPill status={t.status === "active" ? "valid" : "invalid"} />
              </div>
              <div className="text-xs text-slate-400 mb-3">{t.tenant_id}</div>
              {t.description && (
                <p className="text-xs text-slate-500 mb-3 line-clamp-2">
                  {t.description}
                </p>
              )}
              <div className="grid grid-cols-3 gap-2 text-center border-t border-slate-100 pt-3">
                <div>
                  <div className="text-sm font-bold text-slate-700">{t.user_count}</div>
                  <div className="text-[11px] text-slate-400">用户</div>
                </div>
                <div>
                  <div className="text-sm font-bold text-slate-700">{t.memory_count}</div>
                  <div className="text-[11px] text-slate-400">记忆</div>
                </div>
                <div>
                  <div className="text-sm font-bold text-slate-700">
                    {t.memory_count
                      ? `${((t.invalid_count / t.memory_count) * 100).toFixed(0)}%`
                      : "-"}
                  </div>
                  <div className="text-[11px] text-slate-400">失效率</div>
                </div>
              </div>
              {t.last_active && (
                <div className="text-[11px] text-slate-400 mt-2">
                  最近活跃: {new Date(t.last_active).toLocaleString()}
                </div>
              )}
            </button>
          ))}
        </div>
      )}

      <CreateTenantDialog open={creating} onClose={() => setCreating(false)} />
    </div>
  );
}
