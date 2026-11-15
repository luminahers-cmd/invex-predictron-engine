import { apiClient } from "./client";
import type {
  BatchJobDetailResponse,
  BatchJobListResponse,
  BatchJobProgressResponse,
  BatchJobRequest,
  BatchJobSummary,
} from "@/lib/types/batch";

export type {
  BatchJobDetailResponse,
  BatchJobListResponse,
  BatchJobProgressResponse,
  BatchJobRequest,
  BatchJobSummary,
};

export async function submitBatchJob(request: BatchJobRequest): Promise<BatchJobSummary> {
  return apiClient.post<BatchJobSummary>("/batch", request);
}

export async function listBatchJobs(offset = 0, limit = 20): Promise<BatchJobListResponse> {
  return apiClient.get<BatchJobListResponse>("/batch", {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function getBatchJob(
  jobId: string,
  offset = 0,
  limit = 100
): Promise<BatchJobDetailResponse> {
  return apiClient.get<BatchJobDetailResponse>(`/batch/${jobId}`, {
    offset: String(offset),
    limit: String(limit),
  });
}

export async function getBatchProgress(jobId: string): Promise<BatchJobProgressResponse> {
  return apiClient.get<BatchJobProgressResponse>(`/batch/${jobId}/progress`);
}

export async function cancelBatchJob(jobId: string): Promise<{ status: string; job_id: string }> {
  return apiClient.post<{ status: string; job_id: string }>(`/batch/${jobId}/cancel`, {});
}