"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import {
  getLearningSummary,
  getLearningPatterns,
  getLearningObservations,
  getLearningConfidence,
  getLearningBias,
  getLearningRecommendations,
  getLearningKnowledge,
  getLearningSector,
  getLearningTechnology,
  getLearningCountry,
  getLearningStage,
  getLearningFounders,
  getLearningBusinessModel,
  getLearningReports,
  getLearningReport,
} from "@/lib/api/learning";
import { ApiError } from "@/lib/api/client";

const SECTIONS: { id: string; label: string; fn: () => Promise<unknown> }[] = [
  { id: "summary", label: "Summary", fn: getLearningSummary },
  { id: "patterns", label: "Patterns", fn: getLearningPatterns },
  { id: "observations", label: "Observations", fn: getLearningObservations },
  { id: "confidence", label: "Confidence", fn: getLearningConfidence },
  { id: "bias", label: "Bias", fn: getLearningBias },
  { id: "recommendations", label: "Recommendations", fn: getLearningRecommendations },
  { id: "knowledge", label: "Knowledge", fn: () => getLearningKnowledge("overall") },
  { id: "sector", label: "Sector", fn: getLearningSector },
  { id: "technology", label: "Technology", fn: getLearningTechnology },
  { id: "country", label: "Country", fn: getLearningCountry },
  { id: "stage", label: "Stage", fn: getLearningStage },
  { id: "founders", label: "Founders", fn: getLearningFounders },
  { id: "business-model", label: "Business Model", fn: getLearningBusinessModel },
  { id: "reports", label: "Reports", fn: getLearningReports },
];

export default function LearningPage() {
  const [tab, setTab] = useState("summary");

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-5xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-6">Learning</h1>
        <div className="flex flex-wrap gap-2 border-b border-border mb-4">
          {SECTIONS.map((s) => (
            <button
              key={s.id}
              onClick={() => setTab(s.id)}
              className={`px-3 py-2 text-sm ${
                tab === s.id ? "border-b-2 border-primary text-foreground" : "text-muted-foreground"
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>

        {SECTIONS.map((s) => (
          <LazySection key={s.id} active={tab === s.id} label={s.label} fn={s.fn} />
        ))}
      </main>
      <Footer />
    </div>
  );
}

function LazySection({ active, label, fn }: { active: boolean; label: string; fn: () => Promise<unknown> }) {
  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["learning", label],
    queryFn: fn,
    enabled: active,
  });

  if (!active) return null;
  if (isLoading) return <p className="text-muted-foreground">Loading {label}…</p>;
  if (isError) {
    return (
      <p className="text-sm text-destructive">
        {error instanceof ApiError ? error.message : `Failed to load ${label}.`}
      </p>
    );
  }
  if (!data) return <p className="text-muted-foreground">No data.</p>;
  return (
    <pre className="overflow-auto rounded-md border border-border bg-card p-3 text-xs">
      {JSON.stringify(data, null, 2)}
    </pre>
  );
}