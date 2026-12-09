import {
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";

import { api, healthApi } from "./client";
import type {
  ConflictChainResponse,
  CorrectResponse,
  CreateTenantRequest,
  EvalRunDetail,
  EvalRunSummary,
  FailedExtractionTask,
  FeedbackResponse,
  FeedbackStatus,
  FeedbackType,
  GovernanceAuditItem,
  HealthResponse,
  MemoryListItem,
  MemoryListResponse,
  MemorySourcesResponse,
  OperationsOverviewResponse,
  RetryExtractionTaskResponse,
  RollbackResponse,
  StatsResponse,
  TenantDetail,
  TenantOverview,
  UpdateTenantRequest,
  UserItem,
} from "./types";

export interface MemoryFilters {
  agent_id?: string;
  memory_type?: string;
  status?: string;
  min_confidence?: number;
  q?: string;
  limit?: number;
  offset?: number;
  order_by?: string;
}

// ----- 记忆列表 / 详情 (按路由参数 tenant/user 查看筛选, 非全局身份) -----

export function useMemories(
  tenantId: string,
  userId: string | undefined,
  filters: MemoryFilters,
) {
  return useQuery({
    queryKey: ["memories", tenantId, userId, filters],
    enabled: !!tenantId,
    queryFn: async () => {
      const { data } = await api.get<MemoryListResponse>("/memories", {
        params: { tenant_id: tenantId, user_id: userId, ...filters },
      });
      return data;
    },
  });
}

// ----- 证据链 (源事件) -----

export function useMemorySources(memoryIntId: number | null) {
  return useQuery({
    queryKey: ["memory-sources", memoryIntId],
    enabled: memoryIntId !== null,
    queryFn: async () => {
      const { data } = await api.get<MemorySourcesResponse>(
        `/admin/memories/${memoryIntId}/sources`,
        { params: { context_window: 2 } },
      );
      return data;
    },
  });
}

// ----- 冲突链路 -----

export function useMemoryTrace(memoryIntId: number | null) {
  return useQuery({
    queryKey: ["memory-trace", memoryIntId],
    enabled: memoryIntId !== null,
    queryFn: async () => {
      const { data } = await api.get<ConflictChainResponse>(
        `/admin/memories/${memoryIntId}/trace`,
        { params: { direction: "both" } },
      );
      return data;
    },
  });
}

export function useMemoryAudits(memoryIntId: number | null) {
  return useQuery({
    queryKey: ["memory-audits", memoryIntId],
    enabled: memoryIntId !== null,
    queryFn: async () => {
      const { data } = await api.get<GovernanceAuditItem[]>(
        `/memories/${memoryIntId}/audits`,
      );
      return data;
    },
  });
}

// ----- 标记可疑 (反馈) -----

export function useCreateFeedback() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: {
      memory_id: number;
      feedback_type: FeedbackType;
      comment?: string;
      reporter?: string;
    }) => {
      const { data } = await api.post("/admin/feedback", vars);
      return data;
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["memories"] }),
  });
}

export interface FeedbackFilters {
  status?: FeedbackStatus;
  feedback_type?: FeedbackType;
  tenant_id?: string;
  user_id?: string;
  limit?: number;
  offset?: number;
}

export function useFeedbacks(filters: FeedbackFilters) {
  return useQuery({
    queryKey: ["feedback", filters],
    queryFn: async () => {
      const { data } = await api.get<FeedbackResponse[]>("/admin/feedback", {
        params: filters,
      });
      return data;
    },
  });
}

export function useUpdateFeedback() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: {
      feedbackId: number;
      status: FeedbackStatus;
      resolutionNote?: string;
    }) => {
      const { data } = await api.put<FeedbackResponse>(
        `/admin/feedback/${vars.feedbackId}`,
        {
          status: vars.status,
          resolution_note: vars.resolutionNote,
          resolved_by: "admin",
        },
      );
      return data;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["feedback"] });
      qc.invalidateQueries({ queryKey: ["memories"] });
    },
  });
}

// ----- 回滚 / 手动失效 -----

export function useRollback() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (memoryIntId: number) => {
      const { data } = await api.post<RollbackResponse>(
        `/memories/${memoryIntId}/rollback`,
        {},
      );
      return data;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["memories"] });
      qc.invalidateQueries({ queryKey: ["memory-trace"] });
      qc.invalidateQueries({ queryKey: ["memory-audits"] });
    },
  });
}

export function useInvalidate() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: { memoryIntId: number; reason: string; feedbackId?: number }) => {
      const { data } = await api.post<MemoryListItem>(
        `/memories/${vars.memoryIntId}/invalidate`,
        { reason: vars.reason, feedback_id: vars.feedbackId },
      );
      return data;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["memories"] });
      qc.invalidateQueries({ queryKey: ["memory-trace"] });
      qc.invalidateQueries({ queryKey: ["memory-audits"] });
      qc.invalidateQueries({ queryKey: ["feedback"] });
    },
  });
}

export function useCorrectMemory() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: {
      memoryIntId: number;
      content: string;
      reason: string;
      feedbackId?: number;
      memoryType?: string;
    }) => {
      const { data } = await api.post<CorrectResponse>(
        `/memories/${vars.memoryIntId}/correct`,
        {
          content: vars.content,
          reason: vars.reason,
          feedback_id: vars.feedbackId,
          memory_type: vars.memoryType,
        },
      );
      return data;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["memories"] });
      qc.invalidateQueries({ queryKey: ["memory-trace"] });
      qc.invalidateQueries({ queryKey: ["memory-audits"] });
      qc.invalidateQueries({ queryKey: ["feedback"] });
      qc.invalidateQueries({ queryKey: ["stats"] });
    },
  });
}

// ----- 统计 (按路由参数 tenant/user) -----

export function useStats(tenantId: string, userId?: string) {
  return useQuery({
    queryKey: ["stats", tenantId, userId],
    enabled: !!tenantId,
    queryFn: async () => {
      const { data } = await api.get<StatsResponse>("/stats", {
        params: { tenant_id: tenantId, user_id: userId },
      });
      return data;
    },
  });
}

// ----- 租户管理 (运营方开通/管理接入系统, 正式实体) -----

export function useTenants() {
  return useQuery({
    queryKey: ["tenants"],
    queryFn: async () => {
      const { data } = await api.get<TenantOverview[]>("/tenants");
      return data;
    },
  });
}

export function useTenantDetail(tenantId: string | null) {
  return useQuery({
    queryKey: ["tenant-detail", tenantId],
    enabled: !!tenantId,
    queryFn: async () => {
      const { data } = await api.get<TenantDetail>(`/tenants/${tenantId}`);
      return data;
    },
  });
}

export function useCreateTenant() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: CreateTenantRequest) => {
      const { data } = await api.post<TenantDetail>("/tenants", vars);
      return data;
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["tenants"] }),
  });
}

export function useUpdateTenant() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: { tenantId: string; body: UpdateTenantRequest }) => {
      const { data } = await api.put<TenantDetail>(
        `/tenants/${vars.tenantId}`,
        vars.body,
      );
      return data;
    },
    onSuccess: (_, vars) => {
      qc.invalidateQueries({ queryKey: ["tenants"] });
      qc.invalidateQueries({ queryKey: ["tenant-detail", vars.tenantId] });
    },
  });
}

// ----- 用户 (租户内成员, 仅供运营方查看筛选, 非新建) -----

export function useUsers(tenantId: string) {
  return useQuery({
    queryKey: ["users", tenantId],
    enabled: !!tenantId,
    queryFn: async () => {
      const { data } = await api.get<UserItem[]>("/users", {
        params: { tenant_id: tenantId },
      });
      return data;
    },
  });
}

// ----- 健康检查 -----

export function useHealth() {
  return useQuery({
    queryKey: ["health"],
    refetchInterval: 15000,
    queryFn: async () => {
      const { data } = await healthApi.get<HealthResponse>("/health");
      return data;
    },
  });
}

// ----- 评测 -----

export function useEvalDatasets() {
  return useQuery({
    queryKey: ["eval-datasets"],
    queryFn: async () => {
      const { data } = await api.get<{ datasets: string[] }>("/eval/datasets");
      return data.datasets;
    },
  });
}

export function useEvalRuns() {
  return useQuery({
    queryKey: ["eval-runs"],
    refetchInterval: (query) =>
      query.state.data?.some((run) => run.status === "running") ? 3000 : false,
    queryFn: async () => {
      const { data } = await api.get<EvalRunSummary[]>("/eval/runs");
      return data;
    },
  });
}

export function useEvalRun(runId: string | null) {
  return useQuery({
    queryKey: ["eval-run", runId],
    enabled: runId !== null,
    refetchInterval: (query) =>
      query.state.data?.status === "running" ? 2000 : false,
    queryFn: async () => {
      const { data } = await api.get<EvalRunDetail>(`/eval/runs/${runId}`);
      return data;
    },
  });
}

export function useCreateEvalRun() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (vars: { dataset: string; mode: EvalRunSummary["mode"] }) => {
      const { data } = await api.post<{ run_id: string }>("/eval/runs", {
        dataset: vars.dataset,
        mode: vars.mode,
      });
      return data;
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["eval-runs"] }),
  });
}

// ----- Operations -----

export function useOperationsOverview() {
  return useQuery({
    queryKey: ["operations-overview"],
    refetchInterval: 15000,
    queryFn: async () => {
      const { data } = await api.get<OperationsOverviewResponse>("/ops/overview");
      return data;
    },
  });
}

export function useFailedExtractionTasks(enabled = true) {
  return useQuery({
    queryKey: ["failed-extraction-tasks"],
    enabled,
    refetchInterval: enabled ? 15000 : false,
    queryFn: async () => {
      const { data } = await api.get<FailedExtractionTask[]>("/ops/queue/failed");
      return data;
    },
  });
}

export function useRetryExtractionTask() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (taskId: number) => {
      const { data } = await api.post<RetryExtractionTaskResponse>(
        `/ops/queue/${taskId}/retry`,
      );
      return data;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["operations-overview"] });
      qc.invalidateQueries({ queryKey: ["failed-extraction-tasks"] });
    },
  });
}


