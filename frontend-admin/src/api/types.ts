// API 类型定义 (对应后端 Pydantic 模型, 运营后台子集)
// 关键: 记忆同时携带 int id 与 UUID memory_id, 前端下钻用 int

export type MemoryStatus = "valid" | "invalid";

export interface MemoryListItem {
  id: number; // int 主键 (下钻 admin 接口用)
  memory_id: string; // UUID
  tenant_id: string;
  user_id: string;
  agent_id: string;
  content: string;
  memory_type: string;
  confidence: number;
  status: MemoryStatus;
  valid_from: string;
  valid_to: string | null;
  supersedes_id: number | null;
  superseded_by_id: number | null;
  recall_count: number;
  has_feedback: boolean;
  created_at: string;
}

export interface MemoryListResponse {
  items: MemoryListItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface RollbackResponse {
  restored: MemoryListItem;
  invalidated: MemoryListItem;
}

export interface CorrectResponse {
  corrected: MemoryListItem;
  invalidated: MemoryListItem;
  vector_indexed: boolean;
}

// ----- 证据链 / 冲突链路 (admin) -----

export interface SourceEvent {
  event_id: string;
  event_type: string;
  content: Record<string, unknown>;
  context: Record<string, unknown>[] | null;
  created_at: string;
  metadata: Record<string, unknown> | null;
}

export interface MemorySourcesResponse {
  memory_id: number;
  memory_content: string;
  memory_type: string;
  confidence: number;
  source_events: SourceEvent[];
}

export interface ConflictChainNode {
  memory_id: string;
  content: string;
  memory_type: string;
  confidence: number;
  valid_from: string;
  valid_to: string | null;
  supersedes_id: number | null;
  superseded_by_id: number | null;
  created_at: string;
}

export interface ConflictChainResponse {
  memory_id: number;
  chain: ConflictChainNode[];
  total_nodes: number;
}

// ----- 反馈 -----

export type FeedbackType = "incorrect" | "outdated" | "conflict" | "correct";
export type FeedbackStatus = "pending" | "reviewed" | "resolved";

export interface FeedbackResponse {
  id: number;
  memory_id: number;
  memory_uuid: string;
  memory_content: string;
  memory_status: MemoryStatus;
  tenant_id: string;
  user_id: string;
  feedback_type: FeedbackType;
  comment: string | null;
  reporter: string | null;
  status: FeedbackStatus;
  resolution_note: string | null;
  resolved_by: string | null;
  created_at: string;
  resolved_at: string | null;
}

export interface GovernanceAuditItem {
  id: number;
  action: "manual_invalidate" | "manual_correct" | "rollback_supersede" | string;
  operator: string | null;
  reason: string | null;
  before_state: Record<string, unknown>;
  after_state: Record<string, unknown>;
  created_at: string;
}

// ----- 统计 -----

export interface StatsResponse {
  memories: {
    total: number;
    valid: number;
    invalid: number;
    superseded: number;
    by_type: Record<string, number>;
    avg_confidence: number;
    conflict_rate: number;
  };
  feedback: {
    total: number;
    by_status: Record<string, number>;
    by_type: Record<string, number>;
  };
  events: { total: number };
}

// ----- 租户管理 (正式实体, 运营方开通/管理接入系统) -----

export type TenantStatus = "active" | "disabled";

export interface TenantOverview {
  id: number;
  tenant_id: string;
  name: string;
  description: string | null;
  status: TenantStatus;
  created_at: string;
  user_count: number;
  memory_count: number;
  invalid_count: number;
  last_active: string | null;
}

export interface TenantDetail {
  id: number;
  tenant_id: string;
  name: string;
  api_key: string;
  description: string | null;
  status: TenantStatus;
  created_at: string;
  updated_at: string;
}

export interface CreateTenantRequest {
  tenant_id: string;
  name: string;
  description?: string;
}

export interface UpdateTenantRequest {
  status?: TenantStatus;
  name?: string;
  description?: string;
}

export interface UserItem {
  user_id: string;
  memory_count: number;
}

// ----- 评测 -----

export interface EvalRunSummary {
  run_id: string;
  dataset: string;
  mode: "full" | "history_concat" | "vector_only" | "keyword_only" | "no_intent" | "no_temporal" | "open_source";
  status: "running" | "completed" | "failed";
  started_at: string;
  finished_at: string | null;
  summary: {
    total_queries: number;
    f1_score: number;
    precision: number;
    recall: number;
    traceability_rate: number;
    invalid_memory_recall_rate: number;
    answer_keyword_accuracy?: number | null;
  } | null;
  error: string | null;
}

export interface EvalMetrics {
  dataset: { name: string; version: string };
  mode: string;
  retrieval_applicable: boolean;
  summary: {
    total_queries: number;
    failed_queries: number;
    empty_results: number;
    success_rate: number;
  };
  accuracy: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
  };
  answer: {
    keyword_accuracy: number | null;
    method: string;
  };
  performance: {
    avg_latency_ms: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
    p99_latency_ms: number;
    throughput_qps: number;
  };
  cost: {
    total_llm_calls: number;
    total_input_tokens: number;
    total_output_tokens: number;
    estimated_cost_usd: number | null;
    pricing_configured: boolean;
    usage_by_kind: Record<string, { calls: number; prompt_tokens: number; completion_tokens: number }>;
  };
  governance: {
    traceability_rate: number;
    invalid_memory_recall_rate: number;
  };
  by_scenario: Record<
    string,
    {
      scenario: string;
      total_queries: number;
      accuracy: {
        accuracy: number;
        precision: number;
        recall: number;
        f1_score: number;
      };
      performance: Record<string, number>;
      answer: { keyword_accuracy: number | null };
    }
  >;
}

export interface EvalRunDetail extends EvalRunSummary {
  result: EvalMetrics | null;
}

// ----- 健康检查 -----

export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
  services: Record<
    string,
    { status: string; message?: string | null; latency_ms?: number | null }
  >;
}

// ----- Operations -----

export interface OperationAlert {
  id: number;
  severity: "warning" | "error" | string;
  alert_type: string;
  message: string;
  tenant_id: string | null;
  tenant_name: string | null;
  created_at: string;
}

export interface LatencyStageSummary {
  key: string;
  label: string;
  average_ms: number | null;
  p95_ms: number | null;
  sample_count: number;
}

export interface OperationsOverviewResponse {
  online_tenants: number;
  today_request_count: number;
  average_latency_ms: number | null;
  queue_pending: number;
  queue_processing: number;
  queue_failed: number;
  oldest_pending_seconds: number | null;
  oldest_processing_seconds: number | null;
  queue_status: "healthy" | "busy" | "warning" | "error" | string;
  queue_message: string;
  latency_stages: LatencyStageSummary[];
  embedding_request_count: number;
  embedding_text_count: number;
  alerts: OperationAlert[];
}

export interface FailedExtractionTask {
  id: number;
  event_id: string;
  tenant_id: string;
  user_id: string;
  retry_count: number;
  max_retries: number;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface RetryExtractionTaskResponse {
  id: number;
  status: string;
  dispatched: boolean;
  message: string;
}
