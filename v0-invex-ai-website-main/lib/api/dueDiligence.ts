import { apiClient } from "./client";
import type { DueDiligenceRequest, DueDiligenceReportResponse } from "@/lib/types/due-diligence";

export type { DueDiligenceRequest, DueDiligenceReportResponse };

export async function generateDueDiligence(
  request: DueDiligenceRequest
): Promise<DueDiligenceReportResponse> {
  return apiClient.post<DueDiligenceReportResponse>("/due-diligence", request);
}