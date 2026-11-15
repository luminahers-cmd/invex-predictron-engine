export interface VentureAnalysisRequest {
  startup_name: string;
  website_url?: string | null;
  description: string;
  pitch_deck_url?: string | null;
  founder_linkedin_urls?: string[];
}

export interface VentureAnalysisResponse {
  id: string | null;
  startup_name: string;
  overall_score: number;
  overall_confidence: number;
  dimension_scores: Array<{ dimension: string; score: number; rationale: string }>;
  decision_category: string | null;
  conviction_level: string | null;
  recommendation_count: number;
  key_recommendations: string[];
  processing_time_ms: number | null;
  engine_version: string | null;
  created_at: string | null;
}

export interface SignalResponse {
  signal_id: string;
  company_id: string;
  signal_type: string;
  timestamp: string;
  source: string;
  provenance: string;
  confidence: number;
  metadata: Record<string, unknown>;
}

export interface SignalTimelineResponse {
  company_id: string;
  signal_count: number;
  signals: SignalResponse[];
  type_counts: Record<string, number>;
  span_days: number;
  first_signal: string | null;
  last_signal: string | null;
}

export interface TrendResultResponse {
  name: string;
  value: number;
  direction: string;
  window_days: number;
  explanation: string;
  available: boolean;
}

export interface SignalTrendsResponse {
  company_id: string;
  trends: Record<string, TrendResultResponse>;
}

export interface SignalAggregationResponse {
  company_id: string;
  recent_activity: Record<string, unknown>;
  momentum_score: number;
  signal_freshness: Record<string, unknown>;
  funding_cadence: Record<string, unknown>;
}

export interface FeatureSnapshotResponse {
  feature_id: string;
  feature_name: string;
  category: string;
  value: unknown;
  value_type: string;
  status: string;
  computed_at: string | null;
}

export interface FeatureSnapshotListResponse {
  company_id: string;
  feature_count: number;
  features: FeatureSnapshotResponse[];
}

export interface GraphNodeResponse {
  node_id: string;
  node_type: string;
  label: string;
  properties: Record<string, unknown>;
  sources: string[];
}

export interface GraphEdgeResponse {
  edge_type: string;
  source_id: string;
  target_id: string;
  properties: Record<string, unknown>;
  sources: string[];
}

export interface KnowledgeGraphSummaryResponse {
  company_id: string | null;
  node_count: number;
  edge_count: number;
  node_type_counts: Record<string, number>;
  edge_type_counts: Record<string, number>;
  connected_components: number;
  density: number;
  nodes: GraphNodeResponse[];
  edges: GraphEdgeResponse[];
  top_connected_nodes: Array<Record<string, unknown>>;
}

export interface TraceNodeResponse {
  node_id: string;
  node_type: string;
  feature_id: string | null;
  label: string;
  value: unknown;
  value_type: string;
  rule: string | null;
  input_node_ids: string[];
  output_node_ids: string[];
}

export interface DecisionTraceResponse {
  company_id: string;
  trace_id: string;
  overall_score: number;
  verdict: string;
  confidence: number;
  nodes: TraceNodeResponse[];
  edges: string[][];
  node_count: number;
  edge_count: number;
}

export interface ContributionResponse {
  feature_id: string;
  feature_name: string;
  category: string;
  contribution_type: string;
  raw_value: unknown;
  normalized_value: number;
  weight: number;
  computed_contribution: number;
  human_explanation: string;
  supporting_evidence: string;
}

export interface ExplanationResponse {
  company_id: string;
  headline: string;
  strengths: string[];
  weaknesses: string[];
  neutral_factors: string[];
  confidence_factors: string[];
  evidence_summary: string;
  recommendation: string;
}

export interface DecisionExplainResponse {
  company_id: string;
  overall_score: number;
  verdict: string;
  confidence: number;
  explanation: ExplanationResponse | null;
  positive_contributions: ContributionResponse[];
  negative_contributions: ContributionResponse[];
  top_strengths: string[];
  top_weaknesses: string[];
}

export interface BenchmarkComparisonResponse {
  startup_name: string;
  composite_score: number;
  benchmark_mean: number;
  benchmark_std_dev: number;
  percentile_rank: number;
  score_z_score: number;
  dimension_comparisons: Record<string, Record<string, number>>;
  category_distribution: Record<string, number>;
  sample_size: number;
}