import { apiClient } from "./client";

export interface HealthResponse {
  status: string;
  version: string;
  engine_reachable: boolean;
  db_healthy: boolean;
  startup_state: string;
}

export interface ReadinessResponse {
  status: string;
  db_healthy: boolean;
  engine_ready: boolean;
  startup_complete: boolean;
}

export async function getHealth(): Promise<HealthResponse> {
  return apiClient.get<HealthResponse>("/health");
}

export async function getReadiness(): Promise<ReadinessResponse> {
  return apiClient.get<ReadinessResponse>("/health/readiness");
}