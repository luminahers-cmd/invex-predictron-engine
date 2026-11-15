import { apiClient } from "./client";
import type {
  ForecastCreateRequest,
  ForecastDetailResponse,
  ForecastListResponse,
  ForecastReconcileResponse,
  ForecastResponse,
  ForecastWriteResponse,
} from "@/lib/types/forecasts";

export type {
  ForecastCreateRequest,
  ForecastDetailResponse,
  ForecastListResponse,
  ForecastReconcileResponse,
  ForecastResponse,
  ForecastWriteResponse,
};

export async function registerForecast(
  payload: ForecastCreateRequest
): Promise<ForecastWriteResponse> {
  return apiClient.post<ForecastWriteResponse>("/forecasts", payload);
}

export async function listForecasts(params?: {
  company_id?: string;
  status?: string;
  offset?: number;
  limit?: number;
}): Promise<ForecastListResponse> {
  const q: Record<string, string> = {};
  if (params?.company_id) q.company_id = params.company_id;
  if (params?.status) q.status = params.status;
  if (params?.offset != null) q.offset = String(params.offset);
  if (params?.limit != null) q.limit = String(params.limit);
  return apiClient.get<ForecastListResponse>("/forecasts", q);
}

export async function getForecast(forecastId: string): Promise<ForecastDetailResponse> {
  return apiClient.get<ForecastDetailResponse>(`/forecasts/${forecastId}`);
}

export async function listForecastsByCompany(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<ForecastListResponse> {
  return listForecasts({ company_id: companyId, offset, limit });
}


export async function reconcileForecast(
  forecastId: string
): Promise<ForecastReconcileResponse> {
  return apiClient.post<ForecastReconcileResponse>(`/forecasts/${forecastId}/reconcile`, {});
}