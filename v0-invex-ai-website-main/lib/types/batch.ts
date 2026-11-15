export type JobStatus = "pending" | "running" | "completed" | "failed" | "cancelled";

export interface BatchJobRequest {
  job_name?: string;
  items: Array<Record<string, unknown>>;
}

export interface BatchJobSummary {
  job_id: string;
  job_name: string;
  status: JobStatus;
  total_items: number;
  completed_items: number;
  failed_items: number;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
  error_message: string | null;
}

export interface BatchJobResultItem {
  index: number;
  status: JobStatus;
  startup_name: string;
  result_id: string | null;
  error: string | null;
  processing_time_ms: number | null;
}

export interface BatchJobDetailResponse {
  job_id: string;
  job_name: string;
  status: JobStatus;
  total_items: number;
  completed_items: number;
  failed_items: number;
  progress_pct: number;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
  error_message: string | null;
  results: BatchJobResultItem[];
  cursor: string | null;
}

export interface BatchJobProgressResponse {
  job_id: string;
  status: JobStatus;
  total_items: number;
  completed_items: number;
  failed_items: number;
  progress_pct: number;
  current_item: string | null;
}

export interface BatchJobListResponse {
  jobs: BatchJobSummary[];
  total: number;
}