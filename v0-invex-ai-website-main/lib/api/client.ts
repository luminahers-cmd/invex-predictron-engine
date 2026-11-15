import { ApiError } from "./errors";
import { getAccessToken } from "./session";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000/api/v1";

interface RequestOptions extends RequestInit {
  params?: Record<string, string>;
  skipAuth?: boolean;
}

function describeError(errorData: unknown, status: number): string {
  if (typeof errorData === "string") {
    return errorData || `API error: ${status}`;
  }
  if (errorData && typeof errorData === "object") {
    const detail = (errorData as Record<string, unknown>).detail;
    if (typeof detail === "string") {
      return detail || `API error: ${status}`;
    }
    if (Array.isArray(detail)) {
      const parts = detail
        .map((item) => {
          if (item && typeof item === "object") {
            const d = item as Record<string, unknown>;
            const loc = Array.isArray(d.loc)
              ? d.loc.filter((p) => typeof p === "string").join(".")
              : "";
            const msg = typeof d.msg === "string" ? d.msg : "";
            return [loc, msg].filter(Boolean).join(": ");
          }
          return String(item);
        })
        .filter(Boolean);
      if (parts.length) return parts.join("; ");
    }
    if (typeof detail === "object" && detail !== null) {
      try {
        return JSON.stringify(detail);
      } catch {
        /* fall through */
      }
    }
  }
  return `API error: ${status}`;
}

async function request<T>(endpoint: string, options: RequestOptions = {}): Promise<T> {
  const { params, headers, skipAuth, ...fetchOptions } = options;

  const url = new URL(`${API_BASE_URL}${endpoint}`);
  if (params) {
    Object.entries(params).forEach(([key, value]) => {
      url.searchParams.append(key, value);
    });
  }

  const defaultHeaders: Record<string, string> = {
    "Content-Type": "application/json",
    ...(headers as Record<string, string> | undefined),
  };

  if (!skipAuth) {
    const token = await getAccessToken();
    if (token) {
      defaultHeaders.Authorization = `Bearer ${token}`;
    }
  }

  const response = await fetch(url.toString(), {
    ...fetchOptions,
    headers: defaultHeaders,
  });

  if (!response.ok) {
    let errorData: unknown;
    try {
      errorData = await response.json();
    } catch {
      errorData = await response.text();
    }
    throw new ApiError(describeError(errorData, response.status), response.status, errorData);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export const apiClient = {
  get: <T>(endpoint: string, params?: Record<string, string>) =>
    request<T>(endpoint, { method: "GET", params }),

  post: <T>(endpoint: string, data: unknown) =>
    request<T>(endpoint, { method: "POST", body: JSON.stringify(data) }),

  put: <T>(endpoint: string, data: unknown) =>
    request<T>(endpoint, { method: "PUT", body: JSON.stringify(data) }),

  delete: <T>(endpoint: string) => request<T>(endpoint, { method: "DELETE" }),
};

export { ApiError };
export type { RequestOptions };