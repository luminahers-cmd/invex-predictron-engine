"use client";

import { useState, useRef } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import {
  submitBatchJob,
  listBatchJobs,
  getBatchJob,
  cancelBatchJob,
} from "@/lib/api/batch";
import { ApiError } from "@/lib/api/client";
import type { BatchJobRequest } from "@/lib/types/batch";

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

export default function BatchPage() {
  const queryClient = useQueryClient();
  const [jobName, setJobName] = useState("");
  const [itemsText, setItemsText] = useState("");
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  const listQuery = useQuery({
    queryKey: ["batch-jobs", offset],
    queryFn: () => listBatchJobs(offset, 20),
  });

  const pollAttempt = useRef(0);
  const detailQuery = useQuery({
    queryKey: ["batch-job", selectedJobId],
    queryFn: () => getBatchJob(selectedJobId as string),
    enabled: !!selectedJobId,
    refetchInterval: (q) => {
      const status = q.state.data?.status;
      if (!status || TERMINAL.has(status)) {
        pollAttempt.current = 0;
        return false;
      }
      const delay = Math.min(2000 * Math.pow(2, pollAttempt.current), 10000);
      pollAttempt.current += 1;
      return delay;
    },
  });

  const submitMutation = useMutation({
    mutationFn: (req: BatchJobRequest) => submitBatchJob(req),
    onSuccess: (data) => {
      setSelectedJobId(data.job_id);
      queryClient.invalidateQueries({ queryKey: ["batch-jobs"] });
    },
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : "Batch submission failed.");
    },
  });

  const cancelMutation = useMutation({
    mutationFn: (jobId: string) => cancelBatchJob(jobId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["batch-job", selectedJobId] });
      queryClient.invalidateQueries({ queryKey: ["batch-jobs"] });
    },
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : "Cancel failed.");
    },
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    let items: Array<Record<string, unknown>> = [];
    try {
      items = JSON.parse(itemsText);
      if (!Array.isArray(items) || items.length === 0) throw new Error("invalid");
    } catch {
      setError("Items must be a JSON array of objects (each with startup_name, description).");
      return;
    }
    submitMutation.mutate({ job_name: jobName, items });
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-5xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-6">Batch Processing</h1>

        <form onSubmit={handleSubmit} className="space-y-4 mb-8">
          <input
            type="text"
            placeholder="Job name (optional)"
            value={jobName}
            onChange={(e) => setJobName(e.target.value)}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
          />
          <textarea
            rows={8}
            placeholder='Items JSON array, e.g. [{"startup_name":"Acme","description":"..."}]'
            value={itemsText}
            onChange={(e) => setItemsText(e.target.value)}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm font-mono"
          />
          {error && (
            <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
              {error}
            </div>
          )}
          <button
            type="submit"
            disabled={submitMutation.isPending}
            className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
          >
            {submitMutation.isPending ? "Submitting…" : "Submit batch"}
          </button>
        </form>

        <h2 className="text-xl font-semibold mb-3">Jobs</h2>
        {listQuery.isLoading && <p className="text-muted-foreground">Loading jobs…</p>}
        {listQuery.isError && (
          <p className="text-sm text-destructive">
            {listQuery.error instanceof ApiError ? listQuery.error.message : "Failed to load jobs."}
          </p>
        )}
        {listQuery.data && listQuery.data.jobs.length === 0 && (
          <p className="text-muted-foreground">No batch jobs.</p>
        )}
        {listQuery.data && listQuery.data.jobs.length > 0 && (
          <>
            <ul className="space-y-2 mb-4">
              {listQuery.data.jobs.map((j) => (
                <li key={j.job_id} className="rounded-md border border-border p-3 text-sm">
                  <button
                    onClick={() => setSelectedJobId(j.job_id)}
                    className="font-medium text-primary hover:underline"
                  >
                    {j.job_name || j.job_id}
                  </button>
                  <span className="ml-3 text-xs text-muted-foreground">
                    {j.status} · {j.completed_items}/{j.total_items}
                  </span>
                </li>
              ))}
            </ul>
            <div className="flex items-center justify-between text-sm">
              <button
                onClick={() => setOffset((o) => Math.max(0, o - 20))}
                disabled={offset === 0}
                className="rounded-md border border-border px-3 py-1 disabled:opacity-50"
              >
                Previous
              </button>
              <span className="text-muted-foreground">
                {offset + 1}–{Math.min(offset + 20, listQuery.data.total)} of {listQuery.data.total}
              </span>
              <button
                onClick={() => setOffset((o) => o + 20)}
                disabled={offset + 20 >= listQuery.data.total}
                className="rounded-md border border-border px-3 py-1 disabled:opacity-50"
              >
                Next
              </button>
            </div>
          </>
        )}

        {selectedJobId && (
          <section className="mt-8 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-xl font-semibold">Job Detail</h2>
              {detailQuery.data && !TERMINAL.has(detailQuery.data.status) && (
                <button
                  onClick={() => cancelMutation.mutate(selectedJobId)}
                  disabled={cancelMutation.isPending}
                  className="text-sm text-destructive underline"
                >
                  Cancel
                </button>
              )}
            </div>
            {detailQuery.isLoading && <p className="text-muted-foreground">Loading…</p>}
            {detailQuery.isError && (
              <p className="text-sm text-destructive">
                {detailQuery.error instanceof ApiError ? detailQuery.error.message : "Failed to load job."}
              </p>
            )}
            {detailQuery.data && (
              <>
                <p className="text-sm">
                  Status: {detailQuery.data.status} · {detailQuery.data.completed_items}/
                  {detailQuery.data.total_items} ({detailQuery.data.progress_pct.toFixed(1)}%)
                </p>
                {detailQuery.data.error_message && (
                  <p className="text-sm text-destructive">{detailQuery.data.error_message}</p>
                )}
                {detailQuery.data.results.length > 0 && (
                  <ul className="space-y-2">
                    {detailQuery.data.results.map((r) => (
                      <li key={r.index} className="rounded-md border border-border p-3 text-sm">
                        <div className="font-medium">{r.startup_name || `Item ${r.index}`}</div>
                        <div className="text-xs text-muted-foreground">
                          {r.status}
                          {r.result_id ? ` · result ${r.result_id}` : ""}
                          {r.processing_time_ms != null ? ` · ${r.processing_time_ms} ms` : ""}
                          {r.error ? ` · ${r.error}` : ""}
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </>
            )}
          </section>
        )}
      </main>
      <Footer />
    </div>
  );
}