export interface SearchRequest {
  query: string;
  search_type?: string;
  offset?: number;
  limit?: number;
}

export interface SearchResultItem {
  result_type: string;
  id: string;
  name: string;
  description: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface SearchResponse {
  query: string;
  search_type: string;
  total: number;
  offset: number;
  limit: number;
  results: SearchResultItem[];
}

export interface SearchByTypeResponse {
  search_type: string;
  total: number;
  offset: number;
  limit: number;
  companies: Array<Record<string, unknown>>;
  signals: Array<Record<string, unknown>>;
  graph_nodes: Array<Record<string, unknown>>;
}