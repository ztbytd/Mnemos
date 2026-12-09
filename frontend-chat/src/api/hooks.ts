import { useMutation, useQuery } from "@tanstack/react-query";

import { useSession } from "@/store/session";

import { api } from "./client";
import type {
  ChatResponse,
  MemoryStatusResponse,
  TenantOverview,
  UserItem,
} from "./types";

// ----- 对话 (把当前身份 tenant/user 透传给后端) -----

export interface ChatVars {
  message: string;
  agentId: string;
  sessionId: string;
  useMemory: boolean;
  writeBack?: boolean;
}

export function useChat() {
  const { tenantId, userId } = useSession();
  return useMutation({
    mutationFn: async (vars: ChatVars): Promise<ChatResponse> => {
      const { data } = await api.post<ChatResponse>("/chat", {
        tenant_id: tenantId,
        user_id: userId,
        agent_id: vars.agentId,
        session_id: vars.sessionId,
        message: vars.message,
        use_memory: vars.useMemory,
        write_back: vars.writeBack ?? true,
      });
      return data;
    },
  });
}

export function useMemoryStatus(eventId: string | null, agentId: string | null) {
  const { tenantId, userId } = useSession();
  return useQuery({
    queryKey: ["chat-memory-status", tenantId, userId, agentId, eventId],
    enabled: Boolean(tenantId && userId && agentId && eventId),
    queryFn: async () => {
      const { data } = await api.get<MemoryStatusResponse>(
        `/chat/memory-status/${eventId}`,
        { params: { tenant_id: tenantId, user_id: userId, agent_id: agentId } },
      );
      return data;
    },
    refetchInterval: (query) => {
      const current = query.state.data?.status;
      return current == null || current === "pending" || current === "processing"
        ? 1000
        : false;
    },
  });
}

// ----- 身份切换: 已有租户/用户 (供下拉选择, 新建则直接输入) -----

export function useTenants() {
  return useQuery({
    queryKey: ["tenants"],
    queryFn: async () => {
      const { data } = await api.get<TenantOverview[]>("/connection/tenants");
      return data;
    },
  });
}

export function useUsers(tenantId: string, apiKey: string, credentialNonce: number) {
  return useQuery({
    queryKey: ["connection-users", tenantId, credentialNonce],
    enabled: !!tenantId && !!apiKey.trim() && credentialNonce > 0,
    retry: false,
    queryFn: async () => {
      const { data } = await api.get<UserItem[]>("/connection/users", {
        params: { tenant_id: tenantId },
        headers: { "X-API-Key": apiKey.trim() },
      });
      return data;
    },
  });
}
