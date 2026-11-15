"use client";

import { useState, type FormEvent, type ReactNode } from "react";
import { useParams } from "next/navigation";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import {
  getCompany,
  getCompanyHistory,
  getCompanyTimeline,
  getCompanyDeltas,
  getCompanyProfile,
  getCompanyHistoryLatest,
  listCompanyOutcomes,
  recordCompanyOutcome,
  getCompanyPerformance,
} from "@/lib/api/companies";
import {
  listForecastsByCompany,
  registerForecast,
  reconcileForecast,
} from "@/lib/api/forecasts";
import type { ForecastResponse } from "@/lib/types/forecasts";
import { ApiError } from "@/lib/api/client";

type Tab = "overview" | "history" | "timeline" | "deltas" | "profile" | "outcomes" | "performance" | "forecasts";

export default function CompanyDetailPage() {
  const params = useParams<{ id: string }>();
  const companyId = params.id as string;
  const [tab, setTab] = useState<Tab>("overview");
  const queryClient = useQueryClient();
  const [outcomeNotes, setOutcomeNotes] = useState("");
  const [submittingOutcome, setSubmittingOutcome] = useState(false);
  const [outcomeMessage, setOutcomeMessage] = useState<string | null>(null);
  const [historyOffset, setHistoryOffset] = useState(0);
  const [timelineOffset, setTimelineOffset] = useState(0);
  const [deltasOffset, setDeltasOffset] = useState(0);
  const [outcomesOffset, setOutcomesOffset] = useState(0);

  const overviewQuery = useQuery({
    queryKey: ["company", companyId],
    queryFn: () => getCompany(companyId),
  });

  const historyQuery = useQuery({
    queryKey: ["company-history", companyId, historyOffset],
    queryFn: () => getCompanyHistory(companyId, historyOffset, 20),
    enabled: tab === "history",
  });

  const timelineQuery = useQuery({
    queryKey: ["company-timeline", companyId, timelineOffset],
    queryFn: () => getCompanyTimeline(companyId, timelineOffset, 20),
    enabled: tab === "timeline",
  });

  const deltasQuery = useQuery({
    queryKey: ["company-deltas", companyId, deltasOffset],
    queryFn: () => getCompanyDeltas(companyId, deltasOffset, 20),
    enabled: tab === "deltas",
  });

  const profileQuery = useQuery({
    queryKey: ["company-profile", companyId],
    queryFn: () => getCompanyProfile(companyId, 0, 20),
    enabled: tab === "profile",
  });

  const latestQuery = useQuery({
    queryKey: ["company-latest", companyId],
    queryFn: () => getCompanyHistoryLatest(companyId),
    enabled: tab === "overview",
  });

  const outcomesQuery = useQuery({
    queryKey: ["company-outcomes", companyId, outcomesOffset],
    queryFn: () => listCompanyOutcomes(companyId, outcomesOffset, 20),
    enabled: tab === "outcomes",
  });

  const performanceQuery = useQuery({
    queryKey: ["company-performance", companyId],
    queryFn: () => getCompanyPerformance(companyId, 0, 20),
    enabled: tab === "performance",
  });

  const [forecastHorizon, setForecastHorizon] = useState<string>("");
  const [registeringForecast, setRegisteringForecast] = useState(false);
  const [forecastMessage, setForecastMessage] = useState<string | null>(null);

  const forecastsQuery = useQuery({
    queryKey: ["company-forecasts", companyId],
    queryFn: () => listForecastsByCompany(companyId, 0, 20),
    enabled: tab === "forecasts",
  });

  const handleRegisterForecast = async (e: FormEvent) => {
    e.preventDefault();
    const snapshotId = overviewQuery.data?.latest_snapshot?.id;
    if (!snapshotId) {
      setForecastMessage("No snapshot available to register a forecast.");
      return;
    }
    setRegisteringForecast(true);
    setForecastMessage(null);
    try {
      const res = await registerForecast({
        company_id: companyId,
        snapshot_id: snapshotId,
        horizon_days: forecastHorizon ? Number(forecastHorizon) : null,
      });
      setForecastMessage(res.created ? "Forecast registered." : "Forecast already registered.");
      await forecastsQuery.refetch();
    } catch (err) {
      setForecastMessage(err instanceof ApiError ? err.message : "Failed to register forecast.");
    } finally {
      setRegisteringForecast(false);
    }
  };

  const handleOutcomeSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSubmittingOutcome(true);
    setOutcomeMessage(null);
    try {
      const res = await recordCompanyOutcome(companyId, {
        outcome: {},
        notes: outcomeNotes,
      });
      setOutcomeMessage(
        res.created ? "Outcome recorded." : "Outcome already recorded."
      );
      await outcomesQuery.refetch();
      queryClient.invalidateQueries({ queryKey: ["company-performance", companyId] });
      queryClient.invalidateQueries({ queryKey: ["company", companyId] });
    } catch (err) {
      setOutcomeMessage(
        err instanceof ApiError ? err.message : "Failed to record outcome."
      );
    } finally {
      setSubmittingOutcome(false);
    }
  };

  const tabs: { id: Tab; label: string }[] = [
    { id: "overview", label: "Overview" },
    { id: "history", label: "History" },
    { id: "timeline", label: "Timeline" },
    { id: "deltas", label: "Deltas" },
    { id: "profile", label: "Profile" },
    { id: "outcomes", label: "Outcomes" },
    { id: "performance", label: "Performance" },
    { id: "forecasts", label: "Forecasts" },
  ];

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-5xl px-4 pt-28 pb-16">
        {overviewQuery.isLoading && <p className="text-muted-foreground">Loading company…</p>}

        {overviewQuery.isError && (
          <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
            {overviewQuery.error instanceof ApiError
              ? overviewQuery.error.message
              : "Failed to load company."}
          </div>
        )}

        {overviewQuery.data && (
          <>
            <div className="mb-6">
              <h1 className="text-3xl font-bold tracking-tight">
                {overviewQuery.data.primary_name}
              </h1>
              <p className="text-sm text-muted-foreground">
                {overviewQuery.data.canonical_name}
                {overviewQuery.data.website ? ` · ${overviewQuery.data.website}` : ""}
              </p>
              <div className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
                <span>Snapshots: {overviewQuery.data.snapshot_count}</span>
                {overviewQuery.data.latest_decision && (
                  <span>Decision: {overviewQuery.data.latest_decision}</span>
                )}
                {overviewQuery.data.latest_confidence != null && (
                  <span>Confidence: {(overviewQuery.data.latest_confidence * 100).toFixed(1)}%</span>
                )}
              </div>
            </div>

            <div className="mb-6 flex flex-wrap gap-2 border-b border-border">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`px-3 py-2 text-sm ${
                    tab === t.id
                      ? "border-b-2 border-primary text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {tab === "overview" && (
              <div className="space-y-4">
                {latestQuery.isLoading && <p className="text-muted-foreground">Loading latest…</p>}
                {latestQuery.data?.entry && (
                  <div className="rounded-lg border border-border bg-card p-4">
                    <h2 className="text-lg font-semibold mb-2">Latest snapshot</h2>
                    <div className="grid grid-cols-2 gap-3 text-sm">
                      <div>Decision: {latestQuery.data.entry.decision ?? "—"}</div>
                      <div>Confidence: {latestQuery.data.entry.confidence != null ? (latestQuery.data.entry.confidence * 100).toFixed(1) + "%" : "—"}</div>
                      <div>Composite: {latestQuery.data.entry.composite_score ?? "—"}</div>
                      <div>Readiness: {latestQuery.data.entry.readiness_score ?? "—"}</div>
                    </div>
                    {latestQuery.data.trend && (
                      <p className="mt-3 text-xs text-muted-foreground">
                        Trend: confidence {latestQuery.data.trend.confidence}, readiness{" "}
                        {latestQuery.data.trend.readiness}, composite {latestQuery.data.trend.composite_score}
                      </p>
                    )}
                  </div>
                )}
                {overviewQuery.data.latest_snapshot && (
                  <div className="rounded-lg border border-border bg-card p-4">
                    <h2 className="text-lg font-semibold mb-2">Latest analysis snapshot</h2>
                    <pre className="overflow-auto text-xs">
                      {JSON.stringify(overviewQuery.data.latest_snapshot, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            )}

            {tab === "history" && (
              <TabPanel query={historyQuery} empty="No history available.">
                {(data) => (
                  <ul className="space-y-2">
                    {data.snapshots.map((s) => (
                      <li key={s.id} className="rounded-md border border-border p-3 text-sm">
                        <div className="font-medium">{s.decision ?? "—"} · {new Date(s.created_at).toLocaleString()}</div>
                        <div className="text-xs text-muted-foreground">
                          Confidence: {s.confidence != null ? (s.confidence * 100).toFixed(1) + "%" : "—"} ·
                          Composite: {s.composite_score ?? "—"} · Readiness: {s.readiness_score ?? "—"}
                        </div>
                      </li>
                    ))}
                  </ul>
                  {data.snapshots.length >= 20 && (
                    <button
                      onClick={() => setHistoryOffset((o) => o + 20)}
                      className="mt-3 text-sm text-primary underline"
                    >
                      Load more
                    </button>
                  )}
                )}
              </TabPanel>
            )}

            {tab === "timeline" && (
              <TabPanel query={timelineQuery} empty="No timeline available.">
                {(data) => (
                  <ul className="space-y-2">
                    {data.entries.map((e) => (
                      <li key={e.snapshot_id} className="rounded-md border border-border p-3 text-sm">
                        <div className="font-medium">{e.decision ?? "—"} · {new Date(e.created_at).toLocaleString()}</div>
                        <div className="text-xs text-muted-foreground">
                          Composite: {e.composite_score ?? "—"} · Readiness: {e.readiness_score ?? "—"} ·
                          Evidence: {e.evidence_count ?? "—"}
                        </div>
                        {e.key_facts.length > 0 && (
                          <ul className="mt-2 list-disc pl-5 text-xs text-muted-foreground">
                            {e.key_facts.slice(0, 5).map((f, i) => (
                              <li key={i}>{f}</li>
                            ))}
                          </ul>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </TabPanel>
            )}

            {tab === "deltas" && (
              <TabPanel query={deltasQuery} empty="No deltas available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data.deltas, null, 2)}
                  </pre>
                )}
              </TabPanel>
            )}

            {tab === "profile" && (
              <TabPanel query={profileQuery} empty="No profile available.">
                {(data) => (
                  <div className="space-y-3 text-sm">
                    <div>Coverage: {data.coverage}</div>
                    <div>Completeness: {(data.completeness.fraction * 100).toFixed(0)}%</div>
                    {data.latest_snapshot && (
                      <div>Latest snapshot: {data.latest_snapshot.decision ?? "—"} ({data.latest_snapshot.id})</div>
                    )}
                    {data.benchmark_summary && (
                      <div className="rounded-md border border-border p-3">
                        <div className="font-medium">Benchmark</div>
                        <pre className="overflow-auto text-xs">
                          {JSON.stringify(data.benchmark_summary, null, 2)}
                        </pre>
                      </div>
                    )}
                    {data.decision_summary && (
                      <div className="rounded-md border border-border p-3">
                        <div className="font-medium">Decision summary</div>
                        <pre className="overflow-auto text-xs">
                          {JSON.stringify(data.decision_summary, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                )}
              </TabPanel>
            )}

            {tab === "outcomes" && (
              <div className="space-y-4">
                {outcomesQuery.isLoading && <p className="text-muted-foreground">Loading outcomes…</p>}
                {outcomesQuery.isError && (
                  <p className="text-sm text-destructive">
                    {outcomesQuery.error instanceof ApiError
                      ? outcomesQuery.error.message
                      : "Failed to load outcomes."}
                  </p>
                )}
                {outcomesQuery.data && outcomesQuery.data.outcomes.length === 0 && (
                  <p className="text-muted-foreground">No outcomes recorded.</p>
                )}
                {outcomesQuery.data && outcomesQuery.data.outcomes.length > 0 && (
                  <ul className="space-y-2">
                    {outcomesQuery.data.outcomes.map((o) => (
                      <li key={o.id} className="rounded-md border border-border p-3 text-sm">
                        <div className="font-medium">
                          {o.verdict} · {new Date(o.occurred_at).toLocaleString()}
                        </div>
                        <div className="text-xs text-muted-foreground">
                          Status: {o.status} · Source: {o.source}
                        </div>
                        {o.notes && <p className="mt-1 text-xs">{o.notes}</p>}
                      </li>
                    ))}
                  </ul>
                  {outcomesQuery.data.outcomes.length >= 20 && (
                    <button
                      onClick={() => setOutcomesOffset((o) => o + 20)}
                      className="mt-3 text-sm text-primary underline"
                    >
                      Load more
                    </button>
                  )}
                )}

                <form onSubmit={handleOutcomeSubmit} className="space-y-3 rounded-lg border border-border bg-card p-4">
                  <h2 className="text-lg font-semibold">Record outcome</h2>
                  <textarea
                    value={outcomeNotes}
                    onChange={(e) => setOutcomeNotes(e.target.value)}
                    rows={3}
                    placeholder="Notes (optional)"
                    className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
                    disabled={submittingOutcome}
                  />
                  {outcomeMessage && (
                    <p className="text-sm text-muted-foreground">{outcomeMessage}</p>
                  )}
                  <button
                    type="submit"
                    disabled={submittingOutcome}
                    className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
                  >
                    {submittingOutcome ? "Recording…" : "Record outcome"}
                  </button>
                </form>
              </div>
            )}

            {tab === "forecasts" && (
              <div className="space-y-4">
                {process.env.NEXT_PUBLIC_FORECASTS_ENABLED === "false" ? (
                  <p className="text-muted-foreground">Forecasting is currently unavailable.</p>
                ) : (
                  <>
                    {forecastsQuery.isLoading && <p className="text-muted-foreground">Loading forecasts…</p>}
                    {forecastsQuery.isError && (
                      <p className="text-sm text-destructive">
                        {forecastsQuery.error instanceof ApiError
                          ? forecastsQuery.error.message
                          : "Failed to load forecasts."}
                      </p>
                    )}
                    {forecastsQuery.data && forecastsQuery.data.forecasts.length === 0 && (
                      <p className="text-muted-foreground">No forecasts recorded.</p>
                    )}
                    {forecastsQuery.data && forecastsQuery.data.forecasts.length > 0 && (
                      <ul className="space-y-2">
                        {forecastsQuery.data.forecasts.map((f: ForecastResponse) => (
                          <li key={f.id} className="rounded-md border border-border p-3 text-sm">
                            <div className="font-medium">
                              {f.status} · {f.decision} · horizon {f.horizon_days}d
                            </div>
                            <div className="text-xs text-muted-foreground">
                              Confidence: {(f.confidence * 100).toFixed(1)}% · Composite: {f.composite_score} ·
                              Due: {new Date(f.due_at).toLocaleString()}
                            </div>
                            <button
                              onClick={async () => {
                                try {
                                  await reconcileForecast(f.id);
                                  await forecastsQuery.refetch();
                                } catch (err) {
                                  setForecastMessage(err instanceof ApiError ? err.message : "Reconcile failed.");
                                }
                              }}
                              className="mt-2 text-xs text-primary underline"
                            >
                              Reconcile
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}

                    <form onSubmit={handleRegisterForecast} className="space-y-3 rounded-lg border border-border bg-card p-4">
                      <h2 className="text-lg font-semibold">Register forecast</h2>
                      <input
                        type="number"
                        min={1}
                        placeholder="Horizon days (optional)"
                        value={forecastHorizon}
                        onChange={(e) => setForecastHorizon(e.target.value)}
                        className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
                        disabled={registeringForecast}
                      />
                      {forecastMessage && (
                        <p className="text-sm text-muted-foreground">{forecastMessage}</p>
                      )}
                      <button
                        type="submit"
                        disabled={registeringForecast}
                        className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
                      >
                        {registeringForecast ? "Registering…" : "Register forecast"}
                      </button>
                    </form>
                  </>
                )}
              </div>
            )}

            {tab === "performance" && (
              <TabPanel query={performanceQuery} empty="No performance data available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </TabPanel>
            )}
          </>
        )}
      </main>
      <Footer />
    </div>
  );
}

interface TabPanelProps {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  query: { isLoading: boolean; isError: boolean; error: unknown; data: any };
  empty: string;
  children: (data: any) => ReactNode;
}

function TabPanel({ query, empty, children }: TabPanelProps) {
  if (query.isLoading) return <p className="text-muted-foreground">Loading…</p>;
  if (query.isError) {
    return (
      <p className="text-sm text-destructive">
        {query.error instanceof ApiError ? query.error.message : "Failed to load."}
      </p>
    );
  }
  if (!query.data) return <p className="text-muted-foreground">{empty}</p>;
  // Handle list-style responses with empty arrays
  const hasItems =
    (Array.isArray(query.data?.entries) && query.data.entries.length > 0) ||
    (Array.isArray(query.data?.snapshots) && query.data.snapshots.length > 0) ||
    (Array.isArray(query.data?.outcomes) && query.data.outcomes.length > 0) ||
    (Array.isArray(query.data?.deltas) && query.data.deltas.length > 0);
  // For responses without arrays (profile, latest, performance), render children
  if (
    !Array.isArray(query.data?.entries) &&
    !Array.isArray(query.data?.snapshots) &&
    !Array.isArray(query.data?.outcomes) &&
    !Array.isArray(query.data?.deltas)
  ) {
    return <>{children(query.data)}</>;
  }
  if (!hasItems) return <p className="text-muted-foreground">{empty}</p>;
  return <>{children(query.data)}</>;
}