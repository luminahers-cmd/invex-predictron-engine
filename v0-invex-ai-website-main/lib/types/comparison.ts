export interface ComparisonRequest {
  company_names: string[];
  descriptions?: Record<string, string>;
  website_urls?: Record<string, string | null>;
}

export interface FeatureDiff {
  feature: string;
  company_a: unknown;
  company_b: unknown;
  difference: number;
  direction: string;
}

export interface FeatureDiffResponse {
  companies: string[];
  feature_diffs: FeatureDiff[];
}

export interface DecisionDiffResponse {
  companies: string[];
  decision_comparison: Array<Record<string, unknown>>;
}

export interface ContributionDiffItem {
  feature: string;
  contributions: Record<string, number>;
  max_contribution: number;
  min_contribution: number;
}

export interface ContributionDiffResponse {
  companies: string[];
  diffs: ContributionDiffItem[];
}

export interface SignalDiffResponse {
  companies: string[];
  signal_comparison: Array<Record<string, unknown>>;
}

export interface KnowledgeGraphDiffResponse {
  companies: string[];
  graph_summary: Record<string, Record<string, unknown>>;
}

export interface BenchmarkComparisonDetail {
  companies: string[];
  benchmark_metrics: Array<Record<string, unknown>>;
}

export interface FullComparisonResponse {
  companies: string[];
  feature_diffs: FeatureDiffResponse;
  decision_diffs: DecisionDiffResponse;
  contribution_diffs: ContributionDiffResponse;
  signal_diffs: SignalDiffResponse;
  knowledge_graph_diffs: KnowledgeGraphDiffResponse;
  benchmark_comparison: BenchmarkComparisonDetail;
  overall_summary: Record<string, unknown>;
}