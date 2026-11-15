import { apiClient } from "./client";
import type {
  SearchRequest,
  SearchResponse,
  SearchByTypeResponse,
} from "@/lib/types/search";

export type { SearchRequest, SearchResponse, SearchByTypeResponse };

export async function searchPost(request: SearchRequest): Promise<SearchResponse> {
  return apiClient.post<SearchResponse>("/search", request);
}

export async function searchGet(params: {
  q: string;
  search_type?: string;
  offset?: number;
  limit?: number;
}): Promise<SearchResponse> {
  const q: Record<string, string> = { q: params.q };
  if (params.search_type) q.search_type = params.search_type;
  if (params.offset != null) q.offset = String(params.offset);
  if (params.limit != null) q.limit = String(params.limit);
  return apiClient.get<SearchResponse>("/search", q);
}

export async function searchByType(
  searchType: string,
  q: string,
  offset = 0,
  limit = 20
): Promise<SearchByTypeResponse> {
  return apiClient.get<SearchByTypeResponse>(`/search/by-type/${searchType}`, {
    q,
    offset: String(offset),
    limit: String(limit),
  });
}