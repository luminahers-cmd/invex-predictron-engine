import { apiClient } from "./client";
import type { UserMeResponse } from "@/lib/types/api";

export async function getMe(): Promise<UserMeResponse> {
  return apiClient.get<UserMeResponse>("/auth/me");
}