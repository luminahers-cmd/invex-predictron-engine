export interface CompanySummary {
  company_id: string;
  canonical_name: string;
  canonical_domain: string | null;
  primary_name: string;
  website: string | null;
  latest_decision: string | null;
  latest_confidence: number | null;
  latest_composite_score: number | null;
  snapshot_count: number;
  first_seen: string;
  last_seen: string;
}

export interface CompanySnapshot {
  id: string;
  company_id: string;
  analysis_id: string;
  report_id: string;
  decision: string | null;
  confidence: number | null;
  composite_score: number | null;
  readiness_score: number | null;
  dimension_scores: Record<string, number>;
  created_at: string;
}

export interface CompanyDetail extends CompanySummary {
  latest_snapshot: CompanySnapshot | null;
}

export interface CompanyListResponse {
  companies: CompanySummary[];
  total: number;
}

export interface CompanyHistoryResponse {
  company_id: string;
  snapshots: CompanySnapshot[];
  total: number;
}

export interface CompanyProfileResponse {
  company_id: string;
  canonical_name: string;
  primary_name: string;
  canonical_domain: string | null;
  website: string | null;
  coverage: string;
  coverage_reasons: string[];
  completeness: { total_fields: number; populated_fields: number; fraction: number; missing_fields: string[] };
  latest_snapshot: CompanySnapshot | null;
  history: { snapshot_count: number; first_seen: string | null; last_seen: string | null; latest_decision: string | null; latest_confidence: number | null; latest_composite_score: number | null };
  offline: Record<string, unknown> | null;
  graph_summary: Record<string, unknown> | null;
  feature_summary: Record<string, unknown> | null;
  signal_summary: Record<string, unknown> | null;
  benchmark_summary: Record<string, unknown> | null;
  decision_summary: Record<string, unknown> | null;
  generated_at: string;
}

export interface TimelineEntry {
  snapshot_id: string;
  company_id: string;
  analysis_id: string;
  report_id: string;
  created_at: string;
  decision: string | null;
  confidence: number | null;
  readiness_score: number | null;
  composite_score: number | null;
  dimension_scores: Record<string, number>;
  benchmark: Record<string, unknown> | null;
  decision_explanation: string[];
  key_facts: string[];
  evidence_count: number | null;
}

export interface TrendSummary {
  confidence: string;
  readiness: string;
  composite_score: string;
  benchmark_percentile: string;
  snapshot_count: number;
}

export interface CompanyTimelineResponse {
  company_id: string;
  total: number;
  entries: TimelineEntry[];
  trend: TrendSummary;
}

export interface CompanyHistoryLatestResponse {
  company_id: string;
  total: number;
  entry: TimelineEntry | null;
  trend: TrendSummary;
}

export interface CompanyDelta {
  [key: string]: unknown;
}

export interface CompanyDeltaListResponse {
  company_id: string;
  total: number;
  deltas: CompanyDelta[];
  trend: TrendSummary;
}

export interface CompanyOutcome {
  id: string;
  company_id: string;
  snapshot_id: string | null;
  source: string;
  occurred_at: string;
  time_horizon_days: number | null;
  outcome: Record<string, unknown>;
  verdict: string;
  verdict_reasoning: string;
  status: string;
  notes: string;
  created_at: string;
}

export interface CompanyOutcomeListResponse {
  company_id: string;
  total: number;
  outcomes: CompanyOutcome[];
}

export interface CompanyOutcomeWriteResponse {
  outcome: CompanyOutcome;
  created: boolean;
  evaluations_created: number;
}

export interface CompanyPerformanceResponse {
  [key: string]: unknown;
}