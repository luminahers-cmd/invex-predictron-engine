import { apiClient } from "./client";
import type {
  PortfolioAnalysisRequest,
  PortfolioAnalysisResponse,
  SimilarityMatrixResponse,
} from "@/lib/types/portfolio";

export type {
  PortfolioAnalysisRequest,
  PortfolioAnalysisResponse,
  SimilarityMatrixResponse,
};

export async function analyzePortfolio(
  request: PortfolioAnalysisRequest
): Promise<PortfolioAnalysisResponse> {
  return apiClient.post<PortfolioAnalysisResponse>("/portfolio", request);
}

export async function analyzePortfolioSimilarity(
  request: PortfolioAnalysisRequest
): Promise<SimilarityMatrixResponse> {
  return apiClient.post<SimilarityMatrixResponse>("/portfolio/similarity", request);
}