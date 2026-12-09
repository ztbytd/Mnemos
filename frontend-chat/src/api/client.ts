import axios from "axios";
import { useSession } from "@/store/session";

import { consumeSseStream } from "./sse";
import type {
  ChatResponse,
  ChatStreamError,
  ChatStreamMeta,
  WriteMemoryResponse,
} from "./types";

// baseURL 走 vite 代理 -> 后端 8000
export const api = axios.create({
  baseURL: "/api/v1",
  timeout: 120000,
});

api.interceptors.request.use((config) => {
  const key = useSession.getState().apiKey;
  if (key) config.headers.set("X-API-Key", key);
  return config;
});

export class ApiRequestError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiRequestError";
  }
}

export interface StreamChatVars {
  tenantId: string;
  userId: string;
  message: string;
  agentId: string;
  sessionId: string;
  useMemory: boolean;
  writeBack?: boolean;
}

export interface StreamChatHandlers {
  onMeta: (meta: ChatStreamMeta) => void;
  onDelta: (text: string) => void;
}

export async function writeMemory(
  tenantId: string,
  userId: string,
  text: string,
  agentId: string,
  sessionId: string,
): Promise<WriteMemoryResponse> {
  const { data } = await api.post<WriteMemoryResponse>("/write", {
    tenant_id: tenantId,
    user_id: userId,
    agent_id: agentId,
    session_id: sessionId,
    event_type: "message",
    content: { role: "user", text },
    metadata: { source: "frontend-chat", interaction_mode: "memory" },
  });
  return data;
}

export async function streamChat(
  vars: StreamChatVars,
  handlers: StreamChatHandlers,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const apiKey = useSession.getState().apiKey.trim();
  const response = await fetch("/api/v1/chat/stream", {
    method: "POST",
    headers: {
      Accept: "text/event-stream",
      "Content-Type": "application/json",
      ...(apiKey ? { "X-API-Key": apiKey } : {}),
    },
    body: JSON.stringify({
      tenant_id: vars.tenantId,
      user_id: vars.userId,
      agent_id: vars.agentId,
      session_id: vars.sessionId,
      message: vars.message,
      use_memory: vars.useMemory,
      write_back: vars.writeBack ?? true,
    }),
    signal,
  });

  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const detail = payload?.detail;
    const message =
      typeof detail === "string"
        ? detail
        : detail?.message ??
          "服务返回错误（状态码 " + response.status + "）";
    throw new ApiRequestError(message, response.status);
  }
  const contentType = response.headers.get("content-type");
  if (!contentType?.includes("text/event-stream")) {
    throw new ApiRequestError("服务未返回 SSE 流式响应", response.status);
  }
  if (!response.body) {
    throw new ApiRequestError("浏览器未提供流式响应内容", response.status);
  }

  let completed: ChatResponse | null = null;
  let metaReceived = false;
  await consumeSseStream(response.body, ({ event, data }) => {
    if (event === "meta") {
      if (metaReceived) {
        throw new ApiRequestError("收到重复的流式元数据", response.status);
      }
      metaReceived = true;
      handlers.onMeta(data as ChatStreamMeta);
      return;
    }
    if (event === "delta") {
      if (!metaReceived || completed !== null) {
        throw new ApiRequestError("回答增量事件顺序无效", response.status);
      }
      const text = (data as { text?: unknown }).text;
      if (typeof text !== "string") {
        throw new ApiRequestError("收到无效的回答增量", response.status);
      }
      handlers.onDelta(text);
      return;
    }
    if (event === "done") {
      if (!metaReceived || completed !== null) {
        throw new ApiRequestError("完成事件顺序无效", response.status);
      }
      completed = data as ChatResponse;
      return;
    }
    if (event === "error") {
      const error = data as ChatStreamError;
      throw new ApiRequestError(error.message || "回答生成中断，请重试", response.status);
    }
  });

  if (completed === null) {
    throw new ApiRequestError("流式连接在完成事件之前结束", response.status);
  }
  return completed;
}

export function extractErrorMessage(err: unknown): string {
  if (err instanceof ApiRequestError) return err.message;
  if (axios.isAxiosError(err)) {
    // 优先用后端返回的 detail 文案
    const detail = err.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (detail?.message) return detail.message;

    // 网络层 / 无响应
    if (err.code === "ERR_NETWORK" || !err.response) {
      return "无法连接到服务，请确认后端服务已启动";
    }

    // 按状态码给友好提示
    const status = err.response.status;
    if (status === 500)
      return "服务处理出错，可能是未配置模型 API Key 或抽取模型不可用";
    if (status === 404) return "接口不存在，请确认后端版本匹配";
    if (status === 401 || status === 403) return "无权访问，请检查接入凭证";
    if (status === 422) return "请求参数有误";
    return `服务返回错误（状态码 ${status}）`;
  }
  if (err instanceof Error) return err.message;
  return String(err);
}

export function isAuthenticationError(err: unknown): boolean {
  if (err instanceof ApiRequestError) {
    return err.status === 401 || err.status === 403;
  }
  if (!axios.isAxiosError(err)) return false;
  return err.response?.status === 401 || err.response?.status === 403;
}
