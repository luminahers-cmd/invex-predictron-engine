export interface ForecastResponse {
  id: string;
  company_id: string;
  snapshot_id: string;
  outcome_id: string | null;
  analysis_timestamp: string;
  due_at: string;
  horizon_days: number;
  status: string;
  decision: string;
  confidence: number;
  composite_score: number;
  engine_version: string;
  schema_version: string;
  reconciled_at: string | null;
  notes: string;
  created_at: string;
  updated_at: string;
}

export interface ForecastEventResponse {
  id: string;
  forecast_id: string;
  event_type: string;
  occurred_at: string;
  payload: Record<string, unknown> | null;
}

export interface ForecastDetailResponse extends ForecastResponse {
  prediction: Record<string, unknown>;
  events: ForecastEventResponse[];
}

export interface ForecastWriteResponse {
  forecast: ForecastResponse;
  created: boolean;
}

export interface ForecastListResponse {
  total: number;
  forecasts: ForecastResponse[];
  offset: number;
  limit: number;
}

export interface ForecastReconcileResponse {
  forecast: ForecastResponse;
  outcome_id: string | null;
  outcome_verdict: string | null;
  evaluations_created: number;
  reconciled: boolean;
}

export interface ForecastCreateRequest {
  company_id: string;
  snapshot_id: string;
  horizon_days?: number | null;
  notes?: string;
}