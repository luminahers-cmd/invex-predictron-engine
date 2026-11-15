import { apiClient } from "./client";
import type { LearningResponse } from "@/lib/types/learning";

export type { LearningResponse };

const DIMENSIONS = [
  "summary",
  "patterns",
  "observations",
  "confidence",
  "bias",
  "recommendations",
  "knowledge",
  "sector",
  "technology",
  "country",
  "stage",
  "founders",
  "business-model",
  "reports",
];

export const LEARNING_DIMENSIONS = DIMENSIONS;

export async function getLearningSummary(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/summary");
}

export async function getLearningPatterns(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/patterns");
}

export async function getLearningObservations(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/observations");
}

export async function getLearningConfidence(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/confidence");
}

export async function getLearningBias(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/bias");
}

export async function getLearningRecommendations(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/recommendations");
}

export async function getLearningKnowledge(dimension: string): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>(`/learning/knowledge/${dimension}`);
}

export async function getLearningSector(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/sector");
}

export async function getLearningTechnology(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/technology");
}

export async function getLearningCountry(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/country");
}

export async function getLearningStage(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/stage");
}

export async function getLearningFounders(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/founders");
}

export async function getLearningBusinessModel(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/business-model");
}

export async function getLearningReports(): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>("/learning/reports");
}

export async function getLearningReport(snapshotId: string): Promise<LearningResponse> {
  return apiClient.get<LearningResponse>(`/learning/reports/${snapshotId}`);
}