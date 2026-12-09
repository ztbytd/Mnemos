import axios from "axios";

// baseURL 走 vite 代理 -> 后端 8000
export const api = axios.create({
  baseURL: "/api/v1",
  timeout: 120000,
});

const ADMIN_KEY_STORAGE = "mnemos-admin-key";
export const ADMIN_UNAUTHORIZED_EVENT = "mnemos-admin-unauthorized";

export function getAdminKey(): string {
  return sessionStorage.getItem(ADMIN_KEY_STORAGE) ?? "";
}

export function setAdminKey(value: string): void {
  if (value) sessionStorage.setItem(ADMIN_KEY_STORAGE, value);
  else sessionStorage.removeItem(ADMIN_KEY_STORAGE);
}

api.interceptors.request.use((config) => {
  const key = getAdminKey();
  if (key) config.headers.set("X-Admin-Key", key);
  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (axios.isAxiosError(error) && error.response?.status === 401 && getAdminKey()) {
      setAdminKey("");
      window.dispatchEvent(new Event(ADMIN_UNAUTHORIZED_EVENT));
    }
    return Promise.reject(error);
  },
);

// 健康检查在 /health (不带 /api/v1 前缀)
export const healthApi = axios.create({
  baseURL: "/",
  timeout: 10000,
});

export function extractErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (detail?.message) return detail.message;
    return err.message;
  }
  return String(err);
}
