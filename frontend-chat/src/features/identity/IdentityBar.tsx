import { useEffect, useState } from "react";
import { createPortal } from "react-dom";

import { useTenants, useUsers } from "@/api/hooks";
import { useSession } from "@/store/session";

export default function IdentityBar() {
  const { tenantId, userId, apiKey, connectionStatus, setIdentity } = useSession();
  const { data: tenants, isLoading: tenantsLoading } = useTenants();

  const [dialogOpen, setDialogOpen] = useState(false);
  const [draftTenantId, setDraftTenantId] = useState("");
  const [draftApiKey, setDraftApiKey] = useState("");
  const [draftUserId, setDraftUserId] = useState("");
  const [showApiKey, setShowApiKey] = useState(false);
  const [credentialNonce, setCredentialNonce] = useState(0);

  const {
    data: users,
    isLoading: usersLoading,
    isError: usersError,
    refetch: refetchUsers,
  } = useUsers(draftTenantId, draftApiKey, credentialNonce);
  const activeTenants = tenants ?? [];
  const currentTenant = activeTenants.find((tenant) => tenant.tenant_id === tenantId);
  const connectionConfigured = !!currentTenant && !!userId && !!apiKey;
  const knownUsers = users ?? [];
  const selectedUserIsKnown = knownUsers.some(
    (user) => user.user_id === draftUserId,
  );

  function openDialog() {
    setDraftTenantId(currentTenant?.tenant_id ?? activeTenants[0]?.tenant_id ?? "");
    setDraftApiKey(apiKey);
    setDraftUserId(userId || "user_001");
    setShowApiKey(false);
    setCredentialNonce((value) => value + 1);
    setDialogOpen(true);
  }

  async function saveConfiguration() {
    const normalizedKey = draftApiKey.trim();
    const normalizedUser = draftUserId.trim();
    if (!draftTenantId || !normalizedKey || !normalizedUser) return;

    // 复用真实的租户用户读取流程确认凭证，不设置独立的模拟验证接口。
    const credentialCheck = await refetchUsers();
    if (credentialCheck.isError) return;

    setIdentity(draftTenantId, normalizedUser, normalizedKey);
    setDialogOpen(false);
  }

  useEffect(() => {
    if (!dialogOpen) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDialogOpen(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [dialogOpen]);

  if (!tenantsLoading && activeTenants.length === 0) {
    return (
      <div className="text-xs text-amber-600">
        尚无可用接入系统，请先在
        <a
          href="http://localhost:3000"
          target="_blank"
          rel="noreferrer"
          className="mx-1 underline hover:text-amber-700"
        >
          运营平台
        </a>
        开通
      </div>
    );
  }

  const canSubmit = !!draftTenantId && !!draftApiKey.trim() && !!draftUserId.trim();
  const statusPresentation =
    connectionStatus === "connected"
      ? { label: "已连接", dot: "bg-emerald-500", text: "text-slate-400" }
      : connectionStatus === "auth_error"
        ? { label: "凭证异常", dot: "bg-red-500", text: "text-red-600" }
        : { label: "已配置", dot: "bg-sky-500", text: "text-slate-400" };
  const userHint = usersLoading
    ? "正在加载该系统的已有用户..."
    : usersError
      ? "凭证无法读取该系统的用户，请检查接入系统与 API Key。"
      : knownUsers.length === 0
        ? "该系统暂无已有用户，请输入新的 user_id。"
        : selectedUserIsKnown
          ? "已选择已有用户；如需新建，请选择“输入新的 user_id”。"
          : "输入新的 user_id；首次产生数据后会归入该用户。";

  return (
    <>
      <button
        type="button"
        onClick={openDialog}
        className={`flex min-w-0 max-w-[19rem] items-center gap-2 rounded-lg border bg-white px-3 py-1.5 text-sm transition hover:border-brand-300 hover:shadow-sm ${
          connectionStatus === "auth_error" ? "border-red-200" : "border-slate-200"
        }`}
        aria-haspopup="dialog"
        title={connectionConfigured ? `${currentTenant.name} · ${userId}` : "配置接入"}
      >
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${
            connectionConfigured ? statusPresentation.dot : "bg-amber-400"
          }`}
        />
        {connectionConfigured ? (
          <>
            <span className={`hidden shrink-0 whitespace-nowrap text-xs md:inline ${statusPresentation.text}`}>
              {statusPresentation.label}
            </span>
            <span className="min-w-0 truncate font-medium text-slate-700">{currentTenant.name}</span>
            <span className="hidden shrink-0 text-slate-300 xl:inline">·</span>
            <span className="hidden min-w-0 truncate text-xs text-slate-500 xl:inline">{userId}</span>
          </>
        ) : (
          <span className="font-medium text-amber-700">配置接入</span>
        )}
        <svg viewBox="0 0 20 20" fill="none" className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true">
          <path d="M10 7.5A2.5 2.5 0 1 0 10 12.5 2.5 2.5 0 0 0 10 7.5Z" stroke="currentColor" strokeWidth="1.5" />
          <path d="m16 10-.9-.5a5.6 5.6 0 0 0-.4-1l.3-1 1-1.7-1.8-1.8-1.7 1-1 .3a5.6 5.6 0 0 0-1-.4L10 4V2H7.5L7 4l-.5.9a5.6 5.6 0 0 0-1 .4l-1-.3-1.7-1L1 5.8l1 1.7.3 1a5.6 5.6 0 0 0-.4 1L1 10l.9.5a5.6 5.6 0 0 0 .4 1l-.3 1-1 1.7L2.8 16l1.7-1 1-.3a5.6 5.6 0 0 0 1 .4l.5.9v2h2.5l.5-2 .5-.9a5.6 5.6 0 0 0 1-.4l1 .3 1.7 1 1.8-1.8-1-1.7-.3-1a5.6 5.6 0 0 0 .4-1l.9-.5Z" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
        </svg>
      </button>

      {dialogOpen &&
        createPortal(
        <div className="fixed inset-0 z-[60] flex items-end justify-center p-0 sm:items-center sm:p-6">
          <button
            type="button"
            className="absolute inset-0 bg-slate-900/30 backdrop-blur-[1px]"
            onClick={() => setDialogOpen(false)}
            aria-label="关闭接入配置"
          />
          <section
            role="dialog"
            aria-modal="true"
            aria-labelledby="connection-dialog-title"
            className="relative z-10 flex max-h-[calc(100dvh-0.5rem)] w-full flex-col overflow-hidden rounded-t-2xl border border-slate-200 bg-white shadow-2xl sm:max-h-[calc(100dvh-3rem)] sm:max-w-lg sm:rounded-2xl"
          >
            <div className="flex shrink-0 items-start justify-between border-b border-slate-100 px-6 py-5">
              <div>
                <h2 id="connection-dialog-title" className="text-lg font-bold text-slate-800">
                  配置接入身份
                </h2>
                <p className="mt-1 text-xs text-slate-500">
                  后续请求将使用这里配置的真实租户凭证和用户标识。
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDialogOpen(false)}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                aria-label="关闭"
              >
                ×
              </button>
            </div>

            <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-6 py-5">
              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">接入系统</span>
                <select
                  value={draftTenantId}
                  onChange={(event) => {
                    setDraftTenantId(event.target.value);
                    setDraftUserId("user_001");
                  }}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
                  autoFocus
                >
                  <option value="">请选择已开通的系统...</option>
                  {activeTenants.map((tenant) => (
                    <option key={tenant.tenant_id} value={tenant.tenant_id}>
                      {tenant.name}（{tenant.tenant_id}）
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">API 凭证</span>
                <div className="relative">
                  <input
                    type={showApiKey ? "text" : "password"}
                    value={draftApiKey}
                    onChange={(event) => setDraftApiKey(event.target.value)}
                    onBlur={() => setCredentialNonce((value) => value + 1)}
                    placeholder="输入该系统的接入 API Key"
                    autoComplete="off"
                    aria-invalid={usersError}
                    aria-describedby="connection-user-hint"
                    className={`w-full rounded-lg border px-3 py-2.5 pr-14 text-sm outline-none focus:ring-2 ${
                      usersError
                        ? "border-red-400 bg-red-50/40 focus:border-red-500 focus:ring-red-100"
                        : "border-slate-300 focus:border-brand-400 focus:ring-brand-100"
                    }`}
                  />
                  <button
                    type="button"
                    onClick={() => setShowApiKey((shown) => !shown)}
                    className="absolute inset-y-0 right-0 px-3 text-xs text-slate-500 hover:text-brand-600"
                  >
                    {showApiKey ? "隐藏" : "显示"}
                  </button>
                </div>
                <span className="mt-1.5 block text-xs text-slate-400">
                  凭证由运营后台分配，仅保存在当前浏览器标签页会话中。
                </span>
              </label>

              <div className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">当前用户</span>
                {knownUsers.length > 0 && (
                  <select
                    value={selectedUserIsKnown ? draftUserId : "__new__"}
                    onChange={(event) => {
                      setDraftUserId(event.target.value === "__new__" ? "" : event.target.value);
                    }}
                    disabled={usersLoading}
                    aria-label="选择已有用户"
                    aria-describedby="connection-user-hint"
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100 disabled:bg-slate-50 disabled:text-slate-400"
                  >
                    {knownUsers.map((user) => (
                      <option key={user.user_id} value={user.user_id}>
                        {user.user_id}（{user.memory_count} 条记忆）
                      </option>
                    ))}
                    <option value="__new__">＋ 输入新的 user_id</option>
                  </select>
                )}

                {(knownUsers.length === 0 || !selectedUserIsKnown) && (
                  <input
                    value={draftUserId}
                    onChange={(event) => setDraftUserId(event.target.value)}
                    placeholder="输入新的 user_id，例如 user_001"
                    aria-label="输入新的用户 ID"
                    aria-describedby="connection-user-hint"
                    className={`w-full rounded-lg border border-slate-300 px-3 py-2.5 text-sm outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100 ${
                      knownUsers.length > 0 ? "mt-2" : ""
                    }`}
                  />
                )}

                <span
                  id="connection-user-hint"
                  role={usersError ? "alert" : "status"}
                  className={`mt-2 block rounded-lg border px-3 py-2 text-sm leading-5 ${
                    usersError
                      ? "border-red-200 bg-red-50 font-medium text-red-800"
                      : usersLoading
                        ? "border-sky-200 bg-sky-50 text-sky-900"
                        : "border-slate-200 bg-slate-50 text-slate-700"
                  }`}
                >
                  {userHint}
                </span>
              </div>
            </div>

            <div className="flex shrink-0 items-center justify-end gap-3 border-t border-slate-100 px-6 py-4">
              <button
                type="button"
                onClick={() => setDialogOpen(false)}
                className="rounded-lg border border-slate-300 px-4 py-2 text-sm text-slate-600 hover:bg-slate-50"
              >
                取消
              </button>
              <button
                type="button"
                onClick={saveConfiguration}
                disabled={!canSubmit || usersLoading}
                className="rounded-lg bg-brand-500 px-4 py-2 text-sm font-medium text-white hover:bg-brand-600 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {usersLoading ? "正在读取…" : "保存配置"}
              </button>
            </div>
          </section>
        </div>,
        document.body,
      )}
    </>
  );
}
