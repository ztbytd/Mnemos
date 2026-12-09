import { create } from "zustand";
import { persist } from "zustand/middleware";

const API_KEY_SESSION_STORAGE_KEY = "mnemos-chat-api-key";

function readSessionApiKey(): string {
  try {
    return window.sessionStorage.getItem(API_KEY_SESSION_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function writeSessionApiKey(apiKey: string): void {
  try {
    if (apiKey) window.sessionStorage.setItem(API_KEY_SESSION_STORAGE_KEY, apiKey);
    else window.sessionStorage.removeItem(API_KEY_SESSION_STORAGE_KEY);
  } catch {
    // 浏览器禁用会话存储时仍允许当前页面继续使用内存状态。
  }
}

// 对话助手作为接入调试客户端，使用真实 tenant/user/API Key 请求 Mnemos。
// tenant_id 是接入方系统标识，user_id 是接入方自己的终端用户标识。
interface SessionState {
  tenantId: string;
  userId: string;
  apiKey: string;
  connectionStatus: "configured" | "connected" | "auth_error";
  setTenant: (t: string) => void;
  setUser: (u: string) => void;
  setApiKey: (key: string) => void;
  setConnectionStatus: (status: SessionState["connectionStatus"]) => void;
  setIdentity: (t: string, u: string, key?: string) => void;
}

export const useSession = create<SessionState>()(
  persist(
    (set) => ({
      tenantId: "",
      userId: "",
      apiKey: readSessionApiKey(),
      connectionStatus: "configured",
      setTenant: (t) => set({ tenantId: t, connectionStatus: "configured" }),
      setUser: (u) => set({ userId: u, connectionStatus: "configured" }),
      setApiKey: (apiKey) => {
        writeSessionApiKey(apiKey);
        set({ apiKey, connectionStatus: "configured" });
      },
      setConnectionStatus: (connectionStatus) => set({ connectionStatus }),
      setIdentity: (t, u, apiKey = "") => {
        writeSessionApiKey(apiKey);
        set({
          tenantId: t,
          userId: u,
          apiKey,
          connectionStatus: "configured",
        });
      },
    }),
    {
      name: "mnemos-chat-session",
      partialize: (state) => ({ tenantId: state.tenantId, userId: state.userId }),
    },
  ),
);
