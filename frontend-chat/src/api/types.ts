// API 类型定义 (对话助手子集)

export interface ChatTurn {
  role: string;
  text: string;
}

export interface RecalledMemory {
  id: number;
  memory_id: string;
  content: string;
  memory_type: string;
  confidence: number;
  agent_id: string;
  valid_to: string | null;
  fact_time_scope: "past" | "current" | "future" | "atemporal" | "unknown" | null;
  fact_valid_from: string | null;
  fact_valid_to: string | null;
  assertion_status: "planned" | "possible" | "conditional" | "completed" | "cancelled" | null;
  event_time_from: string | null;
  event_time_to: string | null;
  recall_score: number | null;
  support_status?: "selected" | "partial" | "contradicted";
  evidence_role?: "answer" | "bridge" | "partial" | "contradiction" | "unknown";
  source_event_ids: string[];
  source_spans?: Array<{
    event_id: string;
    field: string;
    start: number;
    end: number;
    quote: string;
    match: "value" | "memory_content" | "lexical_overlap" | "source_link";
  }>;
  source_events: Array<{
    event_id: string;
    event_type: string;
    content: Record<string, unknown>;
    created_at: string;
  }>;
}

export interface ExtractedMemory {
  id: number;
  memory_id: string;
  content: string;
  memory_type: string;
  confidence: number;
  agent_id: string;
  fact_time_scope: "past" | "current" | "future" | "atemporal" | "unknown" | null;
  fact_valid_from: string | null;
  fact_valid_to: string | null;
  assertion_status: "planned" | "possible" | "conditional" | "completed" | "cancelled" | null;
  event_time_from: string | null;
  event_time_to: string | null;
}

export type MemoryProcessingStatus =
  | "pending"
  | "processing"
  | "completed"
  | "retracted"
  | "failed"
  | "skipped";

export interface RetrievalDiagnostic {
  status: string;
  selected_count: number;
  delivered_count: number;
  evidence_token_count: number | null;
  evidence_token_count_method: string | null;
  evidence_budget: number;
  requested_limit?: number;
  evidence_token_deficit?: number;
  budget_basis: "model_context" | "configured_fallback";
  source_preview_compressed: boolean;
  missing_l0_source_event_ids?: string[];
  required_l0_source_event_count?: number;
  read_l0_source_event_count?: number;
  delivered_l0_source_event_count?: number;
  shortened_l0_source_event_ids?: string[];
  selection_requirements?: Array<{
    need: string;
    answer_ids: number[];
    bridge_ids: number[];
  }>;
}

export interface ChatResponse {
  reply: string;
  agent_id: string;
  used_memory: boolean;
  recalled_memories: RecalledMemory[];
  injected_prompt_preview: string;
  write_event_id: string | null;
  extracted_memories: ExtractedMemory[] | null;
  extraction_queued: boolean;
  memory_status: MemoryProcessingStatus | null;
  latency_ms: { recall: number; llm: number; total: number };
  token_usage: { prompt: number; completion: number } | null;
  citation_repair_usage?: { prompt: number; completion: number } | null;
  citation_repair_applied?: boolean;
  citation_repair_diagnostic?: {
    status: string;
    before_missing: number;
    after_missing: number;
    resolved: number;
    normalized_marker_count?: number;
    under_cited_before?: number;
    under_cited_after?: number;
    coverage_status?: "not_checked" | "complete" | "incomplete" | "uncertain";
    coverage_missing?: string[];
    review_token_count?: number;
    review_token_count_method?: string;
    review_token_budget?: number;
    claim_review?: Array<{
      index: number;
      claim?: string;
      verdict: "supported" | "partial" | "unsupported" | "uncertain" | "nonfactual" | "current_input";
      memory_ids: number[];
      source_quote?: string;
    }>;
  } | null;
  answer_citations?: Array<{
    claim: string;
    start?: number;
    end?: number;
    kind?: "claim" | "heading" | "question" | "nonfactual_reviewed" | "current_input_reviewed";
    requires_citation?: boolean;
    memory_ids: number[];
    invalid_memory_ids: number[];
    invalid_citation_markers?: string[];
    invalid_source_event_ids?: string[];
    unread_source_event_ids?: string[];
    not_visible_source_event_ids?: string[];
    ambiguous_memory_ids?: number[];
    status: "linked" | "inference_basis" | "uncited" | "invalid_id" | "invalid_format" | "bridge_context" | "partial" | "contradiction" | "source_unavailable" | "source_not_visible" | "source_link_only" | "l0_id_mentioned" | "l0_quote_match" | "not_claim" | "current_input" | "ambiguous_source";
    citation_validity?: "valid" | "missing" | "invalid" | "not_required";
    source_role_status?: "answer_or_unknown" | "partial" | "contradiction" | "bridge_only";
    claim_support_verdict?: "not_checked" | "supported" | "partial" | "unsupported" | "uncertain" | "nonfactual" | "current_input";
    missing_support_memory_ids?: number[];
    support_relation?: "unreviewed" | "direct_fact" | "scope_inference" | "nonfactual" | "unsupported" | "current_input";
    current_input_quote?: string;
    classification_basis?: "structure" | "model_review";
    direct_source_event_ids?: string[];
    evidence_refs?: Array<{ memory_id: number; role: string; source_event_ids: string[] }>;
    source_spans: RecalledMemory["source_spans"];
  }>;
  retrieval_diagnostic?: RetrievalDiagnostic | null;
}

export interface ChatStreamMeta {
  session_id: string | null;
  agent_id: string;
  write_event_id: string | null;
  used_memory: boolean;
  recalled_memories: RecalledMemory[];
  injected_prompt_preview: string;
  extraction_queued: boolean;
  memory_status: MemoryProcessingStatus | null;
  latency_ms: { recall: number };
  retrieval_diagnostic?: RetrievalDiagnostic | null;
}

export interface ChatStreamError {
  error: string;
  message: string;
  recoverable: boolean;
}

export interface MemoryStatusResponse {
  event_id: string;
  agent_id: string;
  status: MemoryProcessingStatus;
  memory_count: number;
  retracted_count: number;
  memories: ExtractedMemory[];
  message: string;
}

export interface WriteMemoryResponse {
  event_id: string;
  agent_id: string;
  status: "accepted";
  extraction_queued: boolean;
  created_at: string;
}

// 身份切换用: 接入方系统(租户)与其下用户
export interface TenantOverview {
  tenant_id: string;
  name: string;
}

export interface UserItem {
  user_id: string;
  memory_count: number;
}
