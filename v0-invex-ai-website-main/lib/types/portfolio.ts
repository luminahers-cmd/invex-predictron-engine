export interface PortfolioAnalysisRequest {
  company_names: string[];
  descriptions?: Record<string, string>;
  website_urls?: Record<string, string | null>;
}

export interface PortfolioCompanyScore {
  startup_name: string;
  overall_score: number;
  overall_confidence: number;
  decision_category: string | null;
  conviction_level: string | null;
}

export interface SectorDistribution {
  sector: string;
  count: number;
  percentage: number;
  avg_score: number;
}

export interface StageDistribution {
  stage: string;
  count: number;
  percentage: number;
}

export interface RiskSummary {
  high_risk_count: number;
  medium_risk_count: number;
  low_risk_count: number;
  average_confidence: number;
  risk_factors: string[];
}

export interface ConcentrationRisk {
  sector_concentration: number;
  stage_concentration: number;
  score_variance: number;
  most_concentrated_sector: string | null;
  recommendations: string[];
}

export interface DiversificationScore {
  sector_diversity: number;
  stage_diversity: number;
  geography_diversity: number;
  overall_diversification: number;
  recommendation_count: number;
}

export interface HeatmapCell {
  row_label: string;
  col_label: string;
  value: number;
  label: string;
}

export interface PortfolioAnalysisResponse {
  company_count: number;
  companies: PortfolioCompanyScore[];
  portfolio_score: number;
  sector_distribution: SectorDistribution[];
  stage_distribution: StageDistribution[];
  risk_summary: RiskSummary;
  diversification: DiversificationScore;
  concentration_risk: ConcentrationRisk;
  heatmap_data: HeatmapCell[];
  similarity_matrix: Array<Record<string, unknown>>;
  overall_confidence: number;
  processing_time_ms: number | null;
}

export interface SimilarityMatrixResponse {
  companies: string[];
  matrix: number[][];
  method: string;
}