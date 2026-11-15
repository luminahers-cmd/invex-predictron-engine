"use client";

import { useBackendHealth } from "@/hooks/use-backend-health";

/**
 * Non-visual component that verifies backend connectivity on mount.
 * Renders nothing; logs the result in development.
 */
export function BackendHealthCheck() {
  const { health, readiness, error, loading } = useBackendHealth(
    process.env.NODE_ENV !== "production"
  );

  if (process.env.NODE_ENV === "production") return null;

  if (loading) return null;
  if (error) {
    console.warn("[backend-health] unreachable:", error);
    return null;
  }
  console.info("[backend-health] ok:", health?.status, "| readiness:", readiness?.status);
  return null;
}