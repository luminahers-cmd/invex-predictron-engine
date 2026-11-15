import { apiClient, ApiError } from "./client";
import type { StartupAnalysisRequest, StartupAnalysisResponse, AnalysisDetailResponse } from "@/lib/types/api";

export type { StartupAnalysisRequest, StartupAnalysisResponse, AnalysisDetailResponse };

export async function submitAnalysis(
  data: StartupAnalysisRequest
): Promise<StartupAnalysisResponse> {
  return apiClient.post<StartupAnalysisResponse>("/analyze", data);
}

export async function getAnalysisResult(
  analysisId: string
): Promise<AnalysisDetailResponse> {
  return apiClient.get<AnalysisDetailResponse>(`/analyze/${analysisId}`);
}

export { ApiError };