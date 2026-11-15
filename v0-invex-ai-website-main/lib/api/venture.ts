import { apiClient } from "./client";
import type {
  VentureAnalysisRequest,
  VentureAnalysisResponse,
  SignalTimelineResponse,
  SignalTrendsResponse,
  SignalAggregationResponse,
  FeatureSnapshotListResponse,
  KnowledgeGraphSummaryResponse,
  DecisionTraceResponse,
  DecisionExplainResponse,
  BenchmarkComparisonResponse,
} from "@/lib/types/venture";

export type {
  VentureAnalysisRequest,
  VentureAnalysisResponse,
  SignalTimelineResponse,
  SignalTrendsResponse,
  SignalAggregationResponse,
  FeatureSnapshotListResponse,
  KnowledgeGraphSummaryResponse,
  DecisionTraceResponse,
  DecisionExplainResponse,
  BenchmarkComparisonResponse,
};

export async function analyzeVenture(
  request: VentureAnalysisRequest
): Promise<VentureAnalysisResponse> {
  return apiClient.post<VentureAnalysisResponse>("/venture/analyze", request);
}

export async function explainVenture(
  request: VentureAnalysisRequest
): Promise<DecisionExplainResponse> {
  return apiClient.post<DecisionExplainResponse>("/venture/explain", request);
}

export async function traceVenture(
  request: VentureAnalysisRequest
): Promise<DecisionTraceResponse> {
  return apiClient.post<DecisionTraceResponse>("/venture/trace", request);
}

export async function featuresVenture(
  request: VentureAnalysisRequest
): Promise<FeatureSnapshotListResponse> {
  return apiClient.post<FeatureSnapshotListResponse>("/venture/features", request);
}

export async function getKnowledgeGraph(): Promise<KnowledgeGraphSummaryResponse> {
  return apiClient.get<KnowledgeGraphSummaryResponse>("/venture/knowledge-graph");
}

export async function getSignalsByCompany(
  companyId: string
): Promise<SignalTimelineResponse> {
  return apiClient.get<SignalTimelineResponse>(`/venture/signals/${companyId}`);
}

export async function getSignalsTrendsByCompany(
  companyId: string
): Promise<SignalTrendsResponse> {
  return apiClient.get<SignalTrendsResponse>(`/venture/signals/${companyId}/trends`);
}

export async function getSignalsAggregationByCompany(
  companyId: string
): Promise<SignalAggregationResponse> {
  return apiClient.get<SignalAggregationResponse>(`/venture/signals/${companyId}/aggregation`);
}

export async function benchmarkVenture(
  request: VentureAnalysisRequest
): Promise<BenchmarkComparisonResponse> {
  return apiClient.post<BenchmarkComparisonResponse>("/venture/benchmark", request);
}