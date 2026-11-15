"use client";

import { useEffect, useState, Suspense, type ReactNode } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { getAnalysisResult } from "@/lib/api/analysis";
import { ApiError } from "@/lib/api/client";
import { toAnalysisResult, type AnalysisResult } from "@/lib/data/reportAdapter";
import type { StartupAnalysisResponse } from "@/lib/types/api";
import {
  analyzeVenture,
  explainVenture,
  traceVenture,
  featuresVenture,
  getKnowledgeGraph,
  benchmarkVenture,
} from "@/lib/api/venture";
import type { VentureAnalysisRequest } from "@/lib/types/venture";

function AnalyzeResultsInner() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const id = searchParams.get("id");

  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [summary, setSummary] = useState<StartupAnalysisResponse | null>(null);
  const [saved, setSaved] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [ventureTab, setVentureTab] = useState<string>("signals");

  useEffect(() => {
    let cancelled = false;

    (async () => {
      setLoading(true);
      setError(null);

      if (id) {
        try {
          const detail = await getAnalysisResult(id);
          if (!cancelled) {
            setResult(toAnalysisResult(detail));
            setSaved(true);
          }
        } catch (err) {
          if (!cancelled) {
            setError(err instanceof Error ? err.message : "Failed to load analysis.");
          }
        } finally {
          if (!cancelled) setLoading(false);
        }
        return;
      }

      try {
        const raw = sessionStorage.getItem("analysisResponse");
        if (raw) {
          const parsed = JSON.parse(raw) as StartupAnalysisResponse;
          if (!cancelled) {
            setSummary(parsed);
            setSaved(false);
          }
        } else if (!cancelled) {
          setError("No analysis found. Please submit a new analysis.");
        }
      } catch {
        if (!cancelled) setError("Failed to read stored analysis.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [id]);

  const analysisId = result?.id;

  const ventureRequest: VentureAnalysisRequest | null = result
    ? {
        startup_name: result.startupName,
        website_url: result.websiteUrl || null,
        description: result.description,
      }
    : null;

  const analysisQuery = useQuery({
    queryKey: ["venture-analyze", analysisId],
    queryFn: () => analyzeVenture(ventureRequest as VentureAnalysisRequest),
    enabled: !!ventureRequest && ventureTab === "analyze",
  });
  const explainQuery = useQuery({
    queryKey: ["venture-explain", analysisId],
    queryFn: () => explainVenture(ventureRequest as VentureAnalysisRequest),
    enabled: !!ventureRequest && ventureTab === "explain",
  });
  const traceQuery = useQuery({
    queryKey: ["venture-trace", analysisId],
    queryFn: () => traceVenture(ventureRequest as VentureAnalysisRequest),
    enabled: !!ventureRequest && ventureTab === "trace",
  });
  const featuresQuery = useQuery({
    queryKey: ["venture-features", analysisId],
    queryFn: () => featuresVenture(ventureRequest as VentureAnalysisRequest),
    enabled: !!ventureRequest && ventureTab === "features",
  });
  const graphQuery = useQuery({
    queryKey: ["venture-graph"],
    queryFn: () => getKnowledgeGraph(),
    enabled: ventureTab === "graph",
  });
  const benchmarkQuery = useQuery({
    queryKey: ["venture-benchmark", analysisId],
    queryFn: () => benchmarkVenture(ventureRequest as VentureAnalysisRequest),
    enabled: !!ventureRequest && ventureTab === "benchmark",
  });

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-5xl px-4 pt-28 pb-16">
        <div className="mb-6 flex items-center justify-between">
          <h1 className="text-3xl font-bold tracking-tight">Analysis Results</h1>
          <button
            onClick={() => router.push("/analyze")}
            className="text-sm text-muted-foreground hover:text-foreground"
          >
            New analysis
          </button>
        </div>

        {!saved && (
          <div className="mb-6 rounded-md border border-yellow-500/40 bg-yellow-500/10 px-4 py-3 text-sm text-yellow-200">
            This analysis was not saved (no persistence id). Results are shown from the
            submission response, but history and full report are unavailable.
          </div>
        )}

        {loading && <p className="text-muted-foreground">Loading analysis…</p>}

        {error && (
          <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
            {error}
          </div>
        )}

        {!loading && !error && result && <ResultView result={result} />}

        {!loading && !error && !result && summary && <SummaryView summary={summary} />}

        {result && (
          <section className="mt-8 space-y-4">
            <h2 className="text-2xl font-bold">Venture Intelligence</h2>
            <div className="flex flex-wrap gap-2 border-b border-border">
              {[
                { id: "analyze", label: "Venture Analysis" },
                { id: "features", label: "Features" },
                { id: "graph", label: "Knowledge Graph" },
                { id: "trace", label: "Decision Trace" },
                { id: "explain", label: "Decision Explain" },
                { id: "benchmark", label: "Benchmark" },
              ].map((t) => (
                <button
                  key={t.id}
                  onClick={() => setVentureTab(t.id)}
                  className={`px-3 py-2 text-sm ${
                    ventureTab === t.id
                      ? "border-b-2 border-primary text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {ventureTab === "analyze" && (
              <QueryState query={analysisQuery} empty="No venture analysis available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </QueryState>
            )}
            {ventureTab === "features" && (
              <QueryState query={featuresQuery} empty="No features available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </QueryState>
            )}
            {ventureTab === "graph" && (
              <QueryState query={graphQuery} empty="No graph data available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </QueryState>
            )}
            {ventureTab === "trace" && (
              <QueryState query={traceQuery} empty="No trace available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </QueryState>
            )}
            {ventureTab === "explain" && (
              <QueryState query={explainQuery} empty="No explanation available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </QueryState>
            )}
            {ventureTab === "benchmark" && (
              <QueryState query={benchmarkQuery} empty="No benchmark data available.">
                {(data) => (
                  <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                    {JSON.stringify(data, null, 2)}
                  </pre>
                )}
              </QueryState>
            )}
          </section>
        )}
      </main>
      <Footer />
    </div>
  );
}

export default function AnalyzeResultsPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-background" />}>
      <AnalyzeResultsInner />
    </Suspense>
  );
}

function ScoreCard({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-2xl font-bold">{value.toFixed(1)}</p>
    </div>
  );
}

function ResultView({ result }: { result: AnalysisResult }) {
  return (
    <div className="space-y-8">
      <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
        <ScoreCard label="Venture Score" value={result.ventureScore.overall} />
        <ScoreCard label="Market Opportunity" value={result.ventureScore.marketOpportunity} />
        <ScoreCard label="Funding Readiness" value={result.ventureScore.fundingReadiness} />
        <ScoreCard label="Founder Signal" value={result.ventureScore.founderSignal} />
        <ScoreCard label="Competition" value={result.ventureScore.competition} />
        <ScoreCard label="Investor Match" value={result.ventureScore.investorMatch} />
      </div>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">Startup</h2>
        <p className="text-sm text-muted-foreground">{result.startupName}</p>
        {result.websiteUrl && (
          <a
            href={result.websiteUrl}
            target="_blank"
            rel="noreferrer"
            className="text-sm text-primary underline"
          >
            {result.websiteUrl}
          </a>
        )}
        <p className="text-sm">{result.description}</p>
        <p className="text-xs text-muted-foreground">
          Analyzed: {new Date(result.analyzedAt).toLocaleString()}
        </p>
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">Analysis metadata</h2>
        <div className="grid grid-cols-1 gap-2 text-sm md:grid-cols-3">
          <div className="rounded-md border border-border p-3">
            <p className="text-xs text-muted-foreground">Confidence</p>
            <p className="font-medium">{(result.confidence * 100).toFixed(1)}%</p>
          </div>
          <div className="rounded-md border border-border p-3">
            <p className="text-xs text-muted-foreground">Processing time</p>
            <p className="font-medium">
              {result.processingTimeMs != null ? `${result.processingTimeMs} ms` : "Not available"}
            </p>
          </div>
          <div className="rounded-md border border-border p-3">
            <p className="text-xs text-muted-foreground">Engine version</p>
            <p className="font-medium">{result.engineVersion ?? "Not available"}</p>
          </div>
        </div>
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">Recommendations</h2>
        {result.nextSteps.length === 0 && (
          <p className="text-sm text-muted-foreground">No recommendations returned.</p>
        )}
        <ul className="space-y-2">
          {result.nextSteps.map((step) => (
            <li key={step.priority} className="rounded-md border border-border p-3">
              <p className="font-medium">{step.title}</p>
              <p className="text-sm text-muted-foreground">{step.description}</p>
            </li>
          ))}
        </ul>
      </section>

      {result.keyRisks.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xl font-semibold">Key Risks</h2>
          <ul className="space-y-2">
            {result.keyRisks.map((risk, idx) => (
              <li key={idx} className="rounded-md border border-border p-3">
                <p className="font-medium">
                  {risk.name}{" "}
                  <span className="text-xs text-muted-foreground">({risk.level})</span>
                </p>
                <p className="text-sm text-muted-foreground">{risk.description}</p>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function SummaryView({ summary }: { summary: StartupAnalysisResponse }) {
  return (
    <div className="space-y-6">
      <section className="space-y-2">
        <h2 className="text-xl font-semibold">{summary.startup_name}</h2>
        <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
          <ScoreCard label="Venture Score" value={summary.venture_score / 10} />
          <ScoreCard label="Market Score" value={summary.market_score / 10} />
          <ScoreCard label="Founder Score" value={summary.founder_score / 10} />
          <ScoreCard label="Traction Score" value={summary.traction_score / 10} />
        </div>
        <p className="text-sm text-muted-foreground">
          Confidence: {(summary.confidence * 100).toFixed(1)}%
        </p>
      </section>

      {summary.recommendations.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xl font-semibold">Recommendations</h2>
          <ul className="space-y-2">
            {summary.recommendations.map((rec, idx) => (
              <li key={idx} className="rounded-md border border-border p-3 text-sm">
                {rec}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function QueryState({
  query,
  empty,
  children,
}: {
  query: { isLoading: boolean; isError: boolean; error: unknown; data: unknown };
  empty: string;
  children: (data: unknown) => ReactNode;
}) {
  if (query.isLoading) return <p className="text-muted-foreground">Loading…</p>;
  if (query.isError) {
    return (
      <p className="text-sm text-destructive">
        {query.error instanceof ApiError ? query.error.message : "Failed to load."}
      </p>
    );
  }
  if (!query.data) return <p className="text-muted-foreground">{empty}</p>;
  return <>{children(query.data)}</>;
}

