import { apiClient } from "./client";
import type { ComparisonRequest, FullComparisonResponse } from "@/lib/types/comparison";

export type { ComparisonRequest, FullComparisonResponse };

export async function compareCompanies(
  request: ComparisonRequest
): Promise<FullComparisonResponse> {
  return apiClient.post<FullComparisonResponse>("/compare", request);
}