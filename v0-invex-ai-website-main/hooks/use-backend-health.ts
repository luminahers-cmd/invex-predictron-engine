import { useEffect, useState } from "react";
import { getHealth, getReadiness, type HealthResponse, type ReadinessResponse } from "@/lib/api/health";

export interface BackendHealthState {
  health: HealthResponse | null;
  readiness: ReadinessResponse | null;
  error: string | null;
  loading: boolean;
}

/**
 * Pings the backend health/readiness endpoints on mount. Safe to use in any
 * client component; renders nothing by itself.
 */
export function useBackendHealth(enabled: boolean = true): BackendHealthState {
  const [state, setState] = useState<BackendHealthState>({
    health: null,
    readiness: null,
    error: null,
    loading: enabled,
  });

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;

    (async () => {
      try {
        const [health, readiness] = await Promise.all([getHealth(), getReadiness()]);
        if (!cancelled) {
          setState({ health, readiness, error: null, loading: false });
        }
      } catch (err) {
        if (!cancelled) {
          setState({
            health: null,
            readiness: null,
            error: err instanceof Error ? err.message : "Unknown error",
            loading: false,
          });
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [enabled]);

  return state;
}