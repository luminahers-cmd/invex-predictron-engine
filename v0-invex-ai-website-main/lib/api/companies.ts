import { apiClient } from "./client";
import type {
  CompanySummary,
  CompanyDetail,
  CompanyListResponse,
  CompanyHistoryResponse,
  CompanyProfileResponse,
  CompanyTimelineResponse,
  CompanyHistoryLatestResponse,
  CompanyDeltaListResponse,
  CompanyOutcome,
  CompanyOutcomeListResponse,
  CompanyOutcomeWriteResponse,
  CompanyPerformanceResponse,
} from "@/lib/types/companies";

export type {
  CompanySummary,
  CompanyDetail,
  CompanyListResponse,
  CompanyHistoryResponse,
  CompanyProfileResponse,
  CompanyTimelineResponse,
  CompanyHistoryLatestResponse,
  CompanyDeltaListResponse,
  CompanyOutcome,
  CompanyOutcomeListResponse,
  CompanyOutcomeWriteResponse,
  CompanyPerformanceResponse,
};

export async function listCompanies(
  offset = 0,
  limit = 20
): Promise<CompanyListResponse> {
  return apiClient.get<CompanyListResponse>("/companies", {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function getCompany(companyId: string): Promise<CompanyDetail> {
  return apiClient.get<CompanyDetail>(`/companies/${companyId}`);
}

export async function resolveCompany(params: {
  name: string;
  website?: string;
  domain?: string;
}): Promise<CompanyProfileResponse> {
  const search: Record<string, string> = { name: params.name };
  if (params.website) search.website = params.website;
  if (params.domain) search.domain = params.domain;
  return apiClient.get<CompanyProfileResponse>("/companies/resolve", search);
}

export async function getCompanyHistory(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<CompanyHistoryResponse> {
  return apiClient.get<CompanyHistoryResponse>(`/companies/${companyId}/history`, {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function getCompanyProfile(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<CompanyProfileResponse> {
  return apiClient.get<CompanyProfileResponse>(`/companies/${companyId}/profile`, {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function getCompanyHistoryLatest(
  companyId: string
): Promise<CompanyHistoryLatestResponse> {
  return apiClient.get<CompanyHistoryLatestResponse>(
    `/companies/${companyId}/history/latest`
  );
}

export async function getCompanyTimeline(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<CompanyTimelineResponse> {
  return apiClient.get<CompanyTimelineResponse>(`/companies/${companyId}/timeline`, {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function getCompanyDeltas(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<CompanyDeltaListResponse> {
  return apiClient.get<CompanyDeltaListResponse>(`/companies/${companyId}/deltas`, {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function listCompanyOutcomes(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<CompanyOutcomeListResponse> {
  return apiClient.get<CompanyOutcomeListResponse>(`/companies/${companyId}/outcomes`, {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function recordCompanyOutcome(
  companyId: string,
  payload: { outcome: Record<string, unknown>; snapshot_id?: string | null; occurred_at?: string; source?: string; notes?: string }
): Promise<CompanyOutcomeWriteResponse> {
  return apiClient.post<CompanyOutcomeWriteResponse>(`/companies/${companyId}/outcomes`, payload);
}

export async function getCompanyPerformance(
  companyId: string,
  offset = 0,
  limit = 20
): Promise<CompanyPerformanceResponse> {
  return apiClient.get<CompanyPerformanceResponse>(`/companies/${companyId}/performance`, {
    offset: String(offset),
    limit: String(limit),
  });
}