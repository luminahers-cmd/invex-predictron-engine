"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { listCompanies } from "@/lib/api/companies";
import { ApiError } from "@/lib/api/client";

const PAGE_SIZE = 20;

export default function CompaniesPage() {
  const [offset, setOffset] = useState(0);

  const { data, isLoading, isError, error, refetch } = useQuery({
    queryKey: ["companies", offset],
    queryFn: () => listCompanies(offset, PAGE_SIZE),
  });

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-5xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-6">Companies</h1>

        {isLoading && <p className="text-muted-foreground">Loading companies…</p>}

        {isError && (
          <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
            {error instanceof ApiError ? error.message : "Failed to load companies."}
            <button onClick={() => refetch()} className="ml-3 underline">
              Retry
            </button>
          </div>
        )}

        {!isLoading && !isError && data && data.companies.length === 0 && (
          <p className="text-muted-foreground">No companies found.</p>
        )}

        {!isLoading && !isError && data && data.companies.length > 0 && (
          <>
            <ul className="space-y-3">
              {data.companies.map((c) => (
                <li key={c.company_id} className="rounded-lg border border-border bg-card p-4">
                  <a
                    href={`/companies/${encodeURIComponent(c.company_id)}`}
                    className="text-lg font-semibold text-primary hover:underline"
                  >
                    {c.primary_name}
                  </a>
                  {c.website && (
                    <p className="text-sm text-muted-foreground">{c.website}</p>
                  )}
                  <div className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
                    <span>Snapshots: {c.snapshot_count}</span>
                    {c.latest_decision && <span>Decision: {c.latest_decision}</span>}
                    {c.latest_confidence != null && (
                      <span>Confidence: {(c.latest_confidence * 100).toFixed(1)}%</span>
                    )}
                  </div>
                </li>
              ))}
            </ul>

            <div className="mt-6 flex items-center justify-between text-sm">
              <button
                onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
                disabled={offset === 0}
                className="rounded-md border border-border px-3 py-1 disabled:opacity-50"
              >
                Previous
              </button>
              <span className="text-muted-foreground">
                {offset + 1}–{Math.min(offset + PAGE_SIZE, data.total)} of {data.total}
              </span>
              <button
                onClick={() => setOffset((o) => o + PAGE_SIZE)}
                disabled={offset + PAGE_SIZE >= data.total}
                className="rounded-md border border-border px-3 py-1 disabled:opacity-50"
              >
                Next
              </button>
            </div>
          </>
        )}
      </main>
      <Footer />
    </div>
  );
}