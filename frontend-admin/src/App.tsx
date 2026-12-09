import { NavLink, Navigate, Route, Routes } from "react-router-dom";

import { FormEvent, useEffect, useState } from "react";

import {
  ADMIN_UNAUTHORIZED_EVENT,
  api,
  extractErrorMessage,
  getAdminKey,
  setAdminKey,
} from "@/api/client";
import BrandIcon from "@/components/BrandIcon";
import EvalPage from "@/features/eval/EvalPage";
import FeedbackPage from "@/features/feedback/FeedbackPage";
import OpsPage from "@/features/ops/OpsPage";
import TenantDetailPage from "@/features/tenants/TenantDetailPage";
import TenantListPage from "@/features/tenants/TenantListPage";

// 运营后台: 纯运营方视角, 俯瞰所有接入系统(租户)。
// 无"扮演用户对话/新建用户"能力 —— 用户由接入方运行时透传, 此处仅查看筛选。
function AdminLogin({ onAuthenticated }: { onAuthenticated: () => void }) {
  const [key, setKey] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    const value = key.trim();
    if (!value) return;
    setSubmitting(true);
    setError("");
    try {
      // 直接读取真实受保护资源，凭证通过后才进入后台；不使用模拟验证接口。
      await api.get("/ops/overview", {
        headers: { "X-Admin-Key": value },
        params: { alert_limit: 1 },
      });
      setAdminKey(value);
      onAuthenticated();
    } catch (requestError) {
      setAdminKey("");
      setError(extractErrorMessage(requestError));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="min-h-full flex items-center justify-center bg-slate-50 p-6">
      <form onSubmit={submit} className="w-full max-w-sm rounded-xl bg-white p-6 shadow-sm border border-slate-200">
        <div className="flex items-center gap-3">
          <BrandIcon className="h-12 w-12 shrink-0" />
          <h1 className="text-xl font-bold text-slate-800">Mnemos 运营后台</h1>
        </div>
        <p className="mt-2 text-sm text-slate-500">请输入服务端配置的管理员凭证。凭证仅保存在当前浏览器会话。</p>
        <input
          type="password"
          value={key}
          onChange={(event) => setKey(event.target.value)}
          placeholder="ADMIN_API_KEY"
          autoFocus
          className="mt-5 w-full rounded-lg border border-slate-300 px-3 py-2 outline-none focus:ring-2 focus:ring-brand-200"
        />
        {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
        <button
          type="submit"
          disabled={!key.trim() || submitting}
          className="mt-4 w-full rounded-lg bg-brand-500 px-4 py-2 text-white disabled:opacity-40"
        >
          {submitting ? "验证中…" : "进入后台"}
        </button>
      </form>
    </div>
  );
}

export default function App() {
  const [authState, setAuthState] = useState<"checking" | "authenticated" | "unauthenticated">(
    () => (getAdminKey() ? "checking" : "unauthenticated"),
  );

  useEffect(() => {
    function unauthorized() {
      setAuthState("unauthenticated");
    }
    window.addEventListener(ADMIN_UNAUTHORIZED_EVENT, unauthorized);
    return () => window.removeEventListener(ADMIN_UNAUTHORIZED_EVENT, unauthorized);
  }, []);

  useEffect(() => {
    if (authState !== "checking") return;
    api.get("/ops/overview", { params: { alert_limit: 1 } })
      .then(() => setAuthState("authenticated"))
      .catch(() => {
        setAdminKey("");
        setAuthState("unauthenticated");
      });
  }, [authState]);

  if (authState === "checking") {
    return (
      <div className="flex min-h-full items-center justify-center bg-slate-50 text-sm text-slate-500">
        正在验证管理员凭证…
      </div>
    );
  }

  if (authState === "unauthenticated") {
    return <AdminLogin onAuthenticated={() => setAuthState("authenticated")} />;
  }

  return (
    <div className="flex h-full">
      <aside className="w-56 shrink-0 bg-white border-r border-slate-200 flex flex-col">
        <div className="px-5 py-5 border-b border-slate-100 flex items-center gap-2.5">
          <BrandIcon className="h-9 w-9 shrink-0" />
          <div>
            <div className="text-lg font-bold text-brand-600 leading-none">Mnemos</div>
            <div className="text-xs text-slate-400 mt-1">运营管理后台</div>
          </div>
        </div>
        <nav className="flex-1 p-3 space-y-1">
          <NavLink
            to="/"
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded-lg text-sm transition-colors ${
                isActive
                  ? "bg-brand-50 text-brand-700 font-medium"
                  : "text-slate-600 hover:bg-slate-50"
              }`
            }
          >
            <span>🏢</span> 接入系统 (租户)
          </NavLink>
          <NavLink
            to="/feedback"
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded-lg text-sm transition-colors ${
                isActive
                  ? "bg-brand-50 text-brand-700 font-medium"
                  : "text-slate-600 hover:bg-slate-50"
              }`
            }
          >
            <span>🧭</span> 人工复核
          </NavLink>
          <NavLink
            to="/eval"
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded-lg text-sm transition-colors ${
                isActive
                  ? "bg-brand-50 text-brand-700 font-medium"
                  : "text-slate-600 hover:bg-slate-50"
              }`
            }
          >
            <span>📊</span> 质量评测
          </NavLink>
          <NavLink
            to="/ops"
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded-lg text-sm transition-colors ${
                isActive
                  ? "bg-brand-50 text-brand-700 font-medium"
                  : "text-slate-600 hover:bg-slate-50"
              }`
            }
          >
            <span>📡</span> 运维监控
          </NavLink>
        </nav>
      </aside>

      <main className="flex-1 overflow-auto">
        <Routes>
          <Route path="/" element={<TenantListPage />} />
          <Route path="/tenants/:tenantId" element={<TenantDetailPage />} />
          <Route path="/feedback" element={<FeedbackPage />} />
          <Route path="/eval" element={<EvalPage />} />
          <Route path="/ops" element={<OpsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

