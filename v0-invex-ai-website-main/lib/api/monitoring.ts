import { apiClient } from "./client";
import type { MonitorResponse } from "@/lib/types/monitoring";

export type { MonitorResponse };

export async function getMonitorSummary(): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/summary");
}

export async function getMonitorRollup(): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/rollup");
}

export async function getMonitorHealth(): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/health");
}

export async function getMonitorStale(): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/stale");
}

export async function getMonitorOverdue(): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/overdue");
}

export async function getMonitorReanalysis(): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/reanalysis");
}

export async function getMonitorTrends(period = "daily"): Promise<MonitorResponse> {
  return apiClient.get<MonitorResponse>("/monitor/trends", { period });
}

export async function getMonitorDrift(
  beforeId?: string,
  afterId?: string,
  period = "daily"
): Promise<MonitorResponse> {
  const params: Record<string, string> = { period };
  if (beforeId) params.before_id = beforeId;
  if (afterId) params.after_id = afterId;
  return apiClient.get<MonitorResponse>("/monitor/drift", params);
}