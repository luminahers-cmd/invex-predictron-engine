"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { analyzePortfolio, analyzePortfolioSimilarity } from "@/lib/api/portfolio";
import { ApiError } from "@/lib/api/client";
import type { PortfolioAnalysisRequest, PortfolioAnalysisResponse, SimilarityMatrixResponse } from "@/lib/types/portfolio";

interface Entry {
  name: string;
  description: string;
  website: string;
}

export default function PortfolioPage() {
  const [entries, setEntries] = useState<Entry[]>([
    { name: "", description: "", website: "" },
    { name: "", description: "", website: "" },
  ]);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PortfolioAnalysisResponse | null>(null);
  const [similarity, setSimilarity] = useState<SimilarityMatrixResponse | null>(null);

  const analysisMutation = useMutation({
    mutationFn: (req: PortfolioAnalysisRequest) => analyzePortfolio(req),
    onSuccess: (data) => setResult(data),
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : "Portfolio analysis failed.");
    },
  });

  const similarityMutation = useMutation({
    mutationFn: (req: PortfolioAnalysisRequest) => analyzePortfolioSimilarity(req),
    onSuccess: (data) => setSimilarity(data),
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : "Similarity analysis failed.");
    },
  });

  const buildRequest = (): PortfolioAnalysisRequest | null => {
    const names = entries.map((e) => e.name.trim()).filter(Boolean);
    if (names.length < 2) return null;
    const descriptions: Record<string, string> = {};
    const website_urls: Record<string, string | null> = {};
    entries.forEach((e) => {
      const name = e.name.trim();
      if (!name) return;
      if (e.description.trim()) descriptions[name] = e.description.trim();
      website_urls[name] = e.website.trim() || null;
    });
    return { company_names: names, descriptions, website_urls };
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const req = buildRequest();
    if (!req) {
      setError("Enter at least two startup names.");
      return;
    }
    analysisMutation.mutate(req);
  };

  const handleSimilarity = () => {
    setError(null);
    const req = buildRequest();
    if (!req) {
      setError("Enter at least two startup names.");
      return;
    }
    similarityMutation.mutate(req);
  };

  const updateEntry = (idx: number, field: keyof Entry, value: string) => {
    setEntries((prev) => prev.map((e, i) => (i === idx ? { ...e, [field]: value } : e)));
  };

  const addEntry = () => setEntries((prev) => [...prev, { name: "", description: "", website: "" }]);
  const removeEntry = (idx: number) => setEntries((prev) => prev.filter((_, i) => i !== idx));

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-5xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-6">Portfolio Analysis</h1>

        <form onSubmit={handleSubmit} className="space-y-4">
          {entries.map((entry, idx) => (
            <div key={idx} className="rounded-lg border border-border bg-card p-4 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium">Startup {idx + 1}</span>
                {entries.length > 2 && (
                  <button type="button" onClick={() => removeEntry(idx)} className="text-xs text-destructive">
                    Remove
                  </button>
                )}
              </div>
              <input
                type="text"
                placeholder="Startup name *"
                value={entry.name}
                onChange={(e) => updateEntry(idx, "name", e.target.value)}
                className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              />
              <input
                type="text"
                placeholder="Description (optional)"
                value={entry.description}
                onChange={(e) => updateEntry(idx, "description", e.target.value)}
                className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              />
              <input
                type="url"
                placeholder="Website URL (optional)"
                value={entry.website}
                onChange={(e) => updateEntry(idx, "website", e.target.value)}
                className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              />
            </div>
          ))}

          <button type="button" onClick={addEntry} className="text-sm text-primary underline">
            Add startup
          </button>

          {error && (
            <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
              {error}
            </div>
          )}

          <div className="flex gap-3">
            <button
              type="submit"
              disabled={analysisMutation.isPending}
              className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
            >
              {analysisMutation.isPending ? "Analyzing…" : "Analyze portfolio"}
            </button>
            <button
              type="button"
              onClick={handleSimilarity}
              disabled={similarityMutation.isPending}
              className="rounded-md border border-border px-4 py-2 text-sm font-medium disabled:opacity-50"
            >
              {similarityMutation.isPending ? "Computing…" : "Compute similarity"}
            </button>
          </div>
        </form>

        {result && (
          <section className="mt-8 space-y-6">
            <h2 className="text-2xl font-bold">Portfolio Results</h2>
            <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
              <div className="rounded-lg border border-border bg-card p-4">
                <p className="text-xs text-muted-foreground">Portfolio Score</p>
                <p className="text-2xl font-bold">{result.portfolio_score.toFixed(1)}</p>
              </div>
              <div className="rounded-lg border border-border bg-card p-4">
                <p className="text-xs text-muted-foreground">Companies</p>
                <p className="text-2xl font-bold">{result.company_count}</p>
              </div>
              <div className="rounded-lg border border-border bg-card p-4">
                <p className="text-xs text-muted-foreground">Confidence</p>
                <p className="text-2xl font-bold">{(result.overall_confidence * 100).toFixed(1)}%</p>
              </div>
              <div className="rounded-lg border border-border bg-card p-4">
                <p className="text-xs text-muted-foreground">Processing</p>
                <p className="text-2xl font-bold">
                  {result.processing_time_ms != null ? `${result.processing_time_ms} ms` : "—"}
                </p>
              </div>
            </div>

            <div>
              <h3 className="text-lg font-semibold mb-2">Companies</h3>
              <ul className="space-y-2">
                {result.companies.map((c, i) => (
                  <li key={i} className="rounded-md border border-border p-3 text-sm">
                    <span className="font-medium">{c.startup_name}</span> — {c.overall_score.toFixed(1)} (
                    {c.decision_category ?? "—"})
                  </li>
                ))}
              </ul>
            </div>

            {result.risk_summary && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Risk Summary</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.risk_summary, null, 2)}
                </pre>
              </div>
            )}

            {result.sector_distribution?.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Sector Distribution</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.sector_distribution, null, 2)}
                </pre>
              </div>
            )}

            {result.diversification && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Diversification</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.diversification, null, 2)}
                </pre>
              </div>
            )}

            {result.similarity_matrix?.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Similarity Matrix (from analysis)</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.similarity_matrix, null, 2)}
                </pre>
              </div>
            )}
          </section>
        )}

        {similarity && (
          <section className="mt-8 space-y-3">
            <h2 className="text-2xl font-bold">Similarity Matrix</h2>
            <p className="text-xs text-muted-foreground">Method: {similarity.method}</p>
            <div className="overflow-auto">
              <table className="text-xs border-collapse">
                <thead>
                  <tr>
                    <th className="border border-border p-2" />
                    {similarity.companies.map((c) => (
                      <th key={c} className="border border-border p-2">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {similarity.matrix.map((row, i) => (
                    <tr key={i}>
                      <td className="border border-border p-2 font-medium">{similarity.companies[i]}</td>
                      {row.map((v, j) => (
                        <td key={j} className="border border-border p-2 text-center">{v.toFixed(2)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
      <Footer />
    </div>
  );
}