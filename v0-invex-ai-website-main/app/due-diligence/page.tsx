"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { generateDueDiligence } from "@/lib/api/dueDiligence";
import { ApiError } from "@/lib/api/client";
import type { DueDiligenceRequest, DueDiligenceReportResponse } from "@/lib/types/due-diligence";

export default function DueDiligencePage() {
  const [form, setForm] = useState<DueDiligenceRequest>({
    startup_name: "",
    website_url: "",
    description: "",
    pitch_deck_url: "",
    founder_linkedin_urls: [],
  });
  const [founderInput, setFounderInput] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<DueDiligenceReportResponse | null>(null);

  const mutation = useMutation({
    mutationFn: (req: DueDiligenceRequest) => generateDueDiligence(req),
    onSuccess: (data) => setReport(data),
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : "Due diligence generation failed.");
    },
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!form.startup_name.trim() || form.description.trim().length < 10) {
      setError("Startup name and a description of at least 10 characters are required.");
      return;
    }
    const req: DueDiligenceRequest = {
      startup_name: form.startup_name.trim(),
      website_url: form.website_url?.trim() || null,
      description: form.description.trim(),
      pitch_deck_url: form.pitch_deck_url?.trim() || null,
      founder_linkedin_urls: founderInput
        .split(/[\n,]/)
        .map((s) => s.trim())
        .filter(Boolean),
    };
    mutation.mutate(req);
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-4xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-6">Due Diligence</h1>

        <form onSubmit={handleSubmit} className="space-y-4">
          <input
            type="text"
            placeholder="Startup name *"
            value={form.startup_name}
            onChange={(e) => setForm({ ...form, startup_name: e.target.value })}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
          />
          <input
            type="url"
            placeholder="Website URL"
            value={form.website_url ?? ""}
            onChange={(e) => setForm({ ...form, website_url: e.target.value })}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
          />
          <textarea
            rows={6}
            placeholder="Description *"
            value={form.description}
            onChange={(e) => setForm({ ...form, description: e.target.value })}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
          />
          <input
            type="url"
            placeholder="Pitch deck URL"
            value={form.pitch_deck_url ?? ""}
            onChange={(e) => setForm({ ...form, pitch_deck_url: e.target.value })}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
          />
          <textarea
            rows={3}
            placeholder="Founder LinkedIn URLs (one per line)"
            value={founderInput}
            onChange={(e) => setFounderInput(e.target.value)}
            className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
          />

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
            {mutation.isPending ? "Generating…" : "Generate report"}
          </button>
        </form>

        {report && (
          <section className="mt-8 space-y-6">
            <h2 className="text-2xl font-bold">{report.startup_name}</h2>
            <div className="rounded-lg border border-border bg-card p-4">
              <h3 className="text-lg font-semibold mb-2">Executive Summary</h3>
              <p className="font-medium">{report.executive_summary.headline}</p>
              <p className="text-sm text-muted-foreground">{report.executive_summary.overview}</p>
              <p className="text-xs text-muted-foreground mt-2">
                Confidence: {(report.executive_summary.confidence_level * 100).toFixed(1)}%
              </p>
              {report.executive_summary.key_findings.length > 0 && (
                <ul className="mt-2 list-disc pl-5 text-sm">
                  {report.executive_summary.key_findings.map((f, i) => (
                    <li key={i}>{f}</li>
                  ))}
                </ul>
              )}
            </div>

            {report.strengths.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Strengths</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(report.strengths, null, 2)}
                </pre>
              </div>
            )}
            {report.weaknesses.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Weaknesses</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(report.weaknesses, null, 2)}
                </pre>
              </div>
            )}
            {report.risks.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold mb-2">Risks</h3>
                <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
                  {JSON.stringify(report.risks, null, 2)}
                </pre>
              </div>
            )}
            <div className="text-xs text-muted-foreground">
              Processing time: {report.processing_time_ms != null ? `${report.processing_time_ms} ms` : "—"} ·
              Engine: {report.engine_version ?? "—"}
            </div>
          </section>
        )}
      </main>
      <Footer />
    </div>
  );
}