"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { compareCompanies } from "@/lib/api/comparison";
import { ApiError } from "@/lib/api/client";
import type { ComparisonRequest, FullComparisonResponse } from "@/lib/types/comparison";

interface Entry {
  name: string;
  description: string;
  website: string;
}

export default function ComparePage() {
  const [entries, setEntries] = useState<Entry[]>([
    { name: "", description: "", website: "" },
    { name: "", description: "", website: "" },
  ]);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<FullComparisonResponse | null>(null);

  const mutation = useMutation({
    mutationFn: (req: ComparisonRequest) => compareCompanies(req),
    onSuccess: (data) => setResult(data),
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : "Comparison failed.");
    },
  });

  const buildRequest = (): ComparisonRequest | null => {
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
    mutation.mutate(req);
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
        <h1 className="text-3xl font-bold tracking-tight mb-6">Compare Startups</h1>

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

          <button
            type="submit"
            disabled={mutation.isPending}
            className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
          >
            {mutation.isPending ? "Comparing…" : "Compare"}
          </button>
        </form>

        {result && (
          <section className="mt-8 space-y-6">
            <h2 className="text-2xl font-bold">Comparison Results</h2>
            <p className="text-sm text-muted-foreground">Companies: {result.companies.join(", ")}</p>

            {result.overall_summary && Object.keys(result.overall_summary).length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Overall Summary</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.overall_summary, null, 2)}
                </pre>
              </div>
            )}

            {result.feature_diffs?.feature_diffs?.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Feature Diffs</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.feature_diffs, null, 2)}
                </pre>
              </div>
            )}

            {result.decision_diffs?.decision_comparison?.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Decision Comparison</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.decision_diffs, null, 2)}
                </pre>
              </div>
            )}

            {result.contribution_diffs?.diffs?.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Contribution Diffs</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.contribution_diffs, null, 2)}
                </pre>
              </div>
            )}

            {result.benchmark_comparison?.benchmark_metrics?.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Benchmark Comparison</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(result.benchmark_comparison, null, 2)}
                </pre>
              </div>
            )}
          </section>
        )}
      </main>
      <Footer />
    </div>
  );
}