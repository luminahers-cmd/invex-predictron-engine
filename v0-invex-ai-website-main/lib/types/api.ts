// Shared DTOs mirroring the backend Pydantic schemas.
// Source of truth: backend app/schemas/*.py. Keep in sync; prefer OpenAPI
// codegen (openapi-typescript) once Phase D lands.

export interface StartupAnalysisRequest {
  startup_name: string;
  website_url?: string;
  description: string;
  pitch_deck_url?: string;
  founder_linkedin_urls?: string[];
}

export interface StartupAnalysisResponse {
  id: string | null;
  startup_name: string;
  venture_score: number;
  market_score: number;
  founder_score: number;
  traction_score: number;
  recommendations: string[];
  confidence: number;
  forecast_id: string | null;
}

export interface AnalysisDetailResponse {
  id: string;
  startup_name: string;
  website: string;
  description: string;
  pitch_deck_url: string | null;
  founder_linkedin_urls: string[];
  venture_score: number;
  market_score: number;
  founder_score: number;
  traction_score: number;
  recommendations: string[];
  confidence: number;
  engine_version: string | null;
  processing_time_ms: number | null;
  full_report: Record<string, unknown>;
  created_at: string;
}

export interface UserMeResponse {
  sub: string;
  email: string | null;
  role: string | null;
  aud: string | null;
}