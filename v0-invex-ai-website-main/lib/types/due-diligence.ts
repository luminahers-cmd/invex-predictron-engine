export interface DueDiligenceRequest {
  startup_name: string;
  website_url?: string | null;
  description: string;
  pitch_deck_url?: string | null;
  founder_linkedin_urls?: string[];
}

export interface DueDiligenceReportResponse {
  report_id: string | null;
  startup_name: string;
  executive_summary: {
    headline: string;
    overview: string;
    key_findings: string[];
    confidence_level: number;
  };
  strengths: Array<Record<string, unknown>>;
  weaknesses: Array<Record<string, unknown>>;
  opportunities: Array<Record<string, unknown>>;
  risks: Array<Record<string, unknown>>;
  evidence: Array<Record<string, unknown>>;
  decision_trace: Record<string, unknown>;
  confidence: number;
  supporting_features: Record<string, unknown>;
  benchmark_context: Record<string, unknown>;
  processing_time_ms: number | null;
  engine_version: string | null;
}