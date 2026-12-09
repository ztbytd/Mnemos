import { useState } from "react";

import { useCreateTenant } from "@/api/hooks";
import { extractErrorMessage } from "@/api/client";

// 开通新接入系统 (= 新建租户): 运营方级操作, 生成接入密钥。
// 用户 (user) 不在此创建 —— 由接入方运行时透传 user_id, 后台仅查看筛选。
export default function CreateTenantDialog({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [tenantId, setTenantId] = useState("");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [createdKey, setCreatedKey] = useState<string | null>(null);
  const createTenant = useCreateTenant();

  if (!open) return null;

  function reset() {
    setTenantId("");
    setName("");
    setDescription("");
    setCreatedKey(null);
    createTenant.reset();
  }

  function handleClose() {
    reset();
    onClose();
  }

  function submit() {
    const tid = tenantId.trim();
    const n = name.trim();
    if (!tid || !n) return;
    createTenant.mutate(
      { tenant_id: tid, name: n, description: description.trim() || undefined },
      { onSuccess: (tenant) => setCreatedKey(tenant.api_key) },
    );
  }

  const inputCls =
    "w-full px-3 py-2 text-sm border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-brand-100 focus:border-brand-500";

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center">
      <div className="absolute inset-0 bg-black/20" onClick={handleClose} />
      <div className="relative bg-white rounded-xl shadow-xl w-[420px] p-5">
        {createdKey ? (
          <div className="space-y-3">
            <h3 className="font-semibold text-slate-800">✅ 接入系统已开通</h3>
            <p className="text-sm text-slate-500">
              请将以下接入密钥交给对接方，仅显示一次：
            </p>
            <div className="bg-slate-900 text-slate-100 text-xs rounded-lg p-3 break-all font-mono">
              {createdKey}
            </div>
            <button
              onClick={handleClose}
              className="w-full px-3 py-2 bg-brand-500 text-white rounded-lg text-sm hover:bg-brand-600"
            >
              完成
            </button>
          </div>
        ) : (
          <div className="space-y-3">
            <h3 className="font-semibold text-slate-800">开通新接入系统</h3>
            <p className="text-xs text-slate-400">
              开通后会生成一个全新的隔离空间 (租户)，与其他系统数据互不相通
            </p>
            <div>
              <label className="text-xs text-slate-500">
                tenant_id（业务标识，全局唯一，建议英文小写）
              </label>
              <input
                value={tenantId}
                onChange={(e) => setTenantId(e.target.value)}
                placeholder="chat_helper"
                className={inputCls}
                autoFocus
              />
            </div>
            <div>
              <label className="text-xs text-slate-500">系统名称</label>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="对话助手 App"
                className={inputCls}
              />
            </div>
            <div>
              <label className="text-xs text-slate-500">描述（可选）</label>
              <textarea
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                className={inputCls}
                rows={2}
              />
            </div>
            {createTenant.isError && (
              <p className="text-xs text-red-500">
                {extractErrorMessage(createTenant.error)}
              </p>
            )}
            <div className="flex gap-2 pt-1">
              <button
                onClick={submit}
                disabled={!tenantId.trim() || !name.trim() || createTenant.isPending}
                className="flex-1 px-3 py-2 bg-brand-500 text-white rounded-lg text-sm hover:bg-brand-600 disabled:opacity-40"
              >
                {createTenant.isPending ? "创建中..." : "确认开通"}
              </button>
              <button
                onClick={handleClose}
                className="px-3 py-2 text-slate-500 border border-slate-200 rounded-lg text-sm hover:bg-slate-50"
              >
                取消
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
