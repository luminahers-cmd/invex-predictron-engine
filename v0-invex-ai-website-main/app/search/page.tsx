"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { searchPost } from "@/lib/api/search";
import { ApiError } from "@/lib/api/client";

const SEARCH_TYPES = [
  "all",
  "company",
  "industry",
  "country",
  "investor",
  "founder",
  "technology",
  "knowledge_graph_node",
  "signal_type",
];

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [searchType, setSearchType] = useState("all");
  const [submitted, setSubmitted] = useState<{ q: string; t: string; offset: number } | null>(null);
  const [offset, setOffset] = useState(0);

  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["search", submitted?.q, submitted?.t, offset],
    queryFn: () =>
      searchPost({
        query: submitted!.q,
        search_type: submitted!.t,
        offset,
        limit: 20,
      }),
    enabled: !!submitted,
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setOffset(0);
    setSubmitted({ q: query.trim(), t: searchType, offset: 0 });
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-4xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-6">Search</h1>

        <form onSubmit={handleSubmit} className="space-y-3 mb-6">
          <div className="flex gap-2">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search venture intelligence…"
              className="flex-1 rounded-md border border-input bg-background px-3 py-2 text-sm"
            />
            <select
              value={searchType}
              onChange={(e) => setSearchType(e.target.value)}
              className="rounded-md border border-input bg-background px-3 py-2 text-sm"
            >
              {SEARCH_TYPES.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
            <button
              type="submit"
              className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
            >
              Search
            </button>
          </div>
        </form>

        {isLoading && <p className="text-muted-foreground">Searching…</p>}

        {isError && (
          <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
            {error instanceof ApiError ? error.message : "Search failed."}
          </div>
        )}

        {!isLoading && !isError && data && data.results.length === 0 && (
          <p className="text-muted-foreground">
            No results found. The dataset may be unavailable or the query matched nothing.
          </p>
        )}

        {!isLoading && !isError && data && data.results.length > 0 && (
          <>
            <p className="text-sm text-muted-foreground mb-3">
              {data.total} result(s) for "{data.query}"
            </p>
            <ul className="space-y-2">
              {data.results.map((r) => (
                <li key={r.id} className="rounded-md border border-border p-3 text-sm">
                  <div className="font-medium">{r.name || r.id}</div>
                  <div className="text-xs text-muted-foreground">
                    {r.result_type} · score {r.score.toFixed(2)}
                  </div>
                  {r.description && <p className="mt-1 text-xs">{r.description}</p>}
                </li>
              ))}
            </ul>

            <div className="mt-6 flex items-center justify-between text-sm">
              <button
                onClick={() => setOffset((o) => Math.max(0, o - 20))}
                disabled={offset === 0}
                className="rounded-md border border-border px-3 py-1 disabled:opacity-50"
              >
                Previous
              </button>
              <span className="text-muted-foreground">
                {offset + 1}–{Math.min(offset + 20, data.total)} of {data.total}
              </span>
              <button
                onClick={() => setOffset((o) => o + 20)}
                disabled={offset + 20 >= data.total}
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