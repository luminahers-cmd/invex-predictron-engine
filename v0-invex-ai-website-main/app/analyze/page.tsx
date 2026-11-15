"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { Navbar } from "@/components/invex/navbar";
import { Footer } from "@/components/invex/footer";
import { submitAnalysis, type StartupAnalysisRequest } from "@/lib/api/analysis";
import { ApiError } from "@/lib/api/client";

interface FormData {
  startupName: string;
  websiteUrl: string;
  description: string;
  pitchDeckUrl: string;
  founderLinkedins: string;
}

interface FormErrors {
  startupName?: string;
  description?: string;
  websiteUrl?: string;
  pitchDeckUrl?: string;
}

export default function AnalyzePage() {
  const router = useRouter();
  const [formData, setFormData] = useState<FormData>({
    startupName: "",
    websiteUrl: "",
    description: "",
    pitchDeckUrl: "",
    founderLinkedins: "",
  });
  const [errors, setErrors] = useState<FormErrors>({});
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const validate = (): boolean => {
    const next: FormErrors = {};
    if (!formData.startupName.trim()) next.startupName = "Startup name is required.";
    if (formData.startupName.trim().length > 255) next.startupName = "Startup name is too long.";
    if (!formData.description.trim()) next.description = "Description is required.";
    if (formData.description.trim().length < 10) next.description = "Description must be at least 10 characters.";
    if (formData.description.trim().length > 5000) next.description = "Description is too long.";
    if (formData.websiteUrl.trim()) {
      try {
        new URL(formData.websiteUrl.trim());
      } catch {
        next.websiteUrl = "Enter a valid URL.";
      }
    }
    if (formData.pitchDeckUrl.trim()) {
      try {
        new URL(formData.pitchDeckUrl.trim());
      } catch {
        next.pitchDeckUrl = "Enter a valid URL.";
      }
    }
    setErrors(next);
    return Object.keys(next).length === 0;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!validate()) return;

    setIsSubmitting(true);
    setSubmitError(null);

    const linkedins = formData.founderLinkedins
      .split(/[\n,]/)
      .map((s) => s.trim())
      .filter(Boolean);

    const requestData: StartupAnalysisRequest = {
      startup_name: formData.startupName.trim(),
      website_url: formData.websiteUrl.trim() || undefined,
      description: formData.description.trim(),
      pitch_deck_url: formData.pitchDeckUrl.trim() || undefined,
      founder_linkedin_urls: linkedins.length ? linkedins : undefined,
    };

    try {
      const response = await submitAnalysis(requestData);
      if (typeof window !== "undefined") {
        sessionStorage.setItem("analysisResponse", JSON.stringify(response));
        sessionStorage.setItem("analyzeFormData", JSON.stringify(formData));
        if (response.id) sessionStorage.setItem("analysisId", response.id);
        else sessionStorage.removeItem("analysisId");
      }
      if (response.id) {
        router.push(`/analyze/results?id=${encodeURIComponent(response.id)}`);
      } else {
        router.push("/analyze/results");
      }
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 422) {
          setSubmitError(err.message || "Validation error. Check your inputs.");
        } else if (err.status === 429) {
          setSubmitError("Too many requests. Please wait and try again.");
        } else if (err.status >= 500) {
          setSubmitError("Analysis service is temporarily unavailable. Please try again.");
        } else {
          setSubmitError(err.message || "Failed to submit analysis.");
        }
      } else {
        setSubmitError("Unable to reach the analysis service. Check your connection.");
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleChange = (field: keyof FormData, value: string) => {
    setFormData((prev) => ({ ...prev, [field]: value }));
    if (errors[field as keyof FormErrors]) {
      setErrors((prev) => ({ ...prev, [field]: undefined }));
    }
    if (submitError) setSubmitError(null);
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main className="container mx-auto max-w-3xl px-4 pt-28 pb-16">
        <h1 className="text-3xl font-bold tracking-tight mb-2">Analyze a Startup</h1>
        <p className="text-muted-foreground mb-8">
          Submit startup details to receive a Predictron venture analysis.
        </p>

        <form onSubmit={handleSubmit} className="space-y-6">
          <div className="space-y-2">
            <label htmlFor="startupName" className="text-sm font-medium">
              Startup name <span className="text-destructive">*</span>
            </label>
            <input
              id="startupName"
              type="text"
              value={formData.startupName}
              onChange={(e) => handleChange("startupName", e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              disabled={isSubmitting}
            />
            {errors.startupName && (
              <p className="text-sm text-destructive">{errors.startupName}</p>
            )}
          </div>

          <div className="space-y-2">
            <label htmlFor="websiteUrl" className="text-sm font-medium">
              Website URL
            </label>
            <input
              id="websiteUrl"
              type="url"
              value={formData.websiteUrl}
              onChange={(e) => handleChange("websiteUrl", e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              disabled={isSubmitting}
            />
            {errors.websiteUrl && (
              <p className="text-sm text-destructive">{errors.websiteUrl}</p>
            )}
          </div>

          <div className="space-y-2">
            <label htmlFor="description" className="text-sm font-medium">
              Description <span className="text-destructive">*</span>
            </label>
            <textarea
              id="description"
              rows={6}
              value={formData.description}
              onChange={(e) => handleChange("description", e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              disabled={isSubmitting}
            />
            {errors.description && (
              <p className="text-sm text-destructive">{errors.description}</p>
            )}
          </div>

          <div className="space-y-2">
            <label htmlFor="pitchDeckUrl" className="text-sm font-medium">
              Pitch deck URL
            </label>
            <input
              id="pitchDeckUrl"
              type="url"
              value={formData.pitchDeckUrl}
              onChange={(e) => handleChange("pitchDeckUrl", e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              disabled={isSubmitting}
            />
            {errors.pitchDeckUrl && (
              <p className="text-sm text-destructive">{errors.pitchDeckUrl}</p>
            )}
          </div>

          <div className="space-y-2">
            <label htmlFor="founderLinkedins" className="text-sm font-medium">
              Founder LinkedIn URLs (one per line)
            </label>
            <textarea
              id="founderLinkedins"
              rows={3}
              value={formData.founderLinkedins}
              onChange={(e) => handleChange("founderLinkedins", e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              disabled={isSubmitting}
            />
          </div>

          {submitError && (
            <div className="rounded-md border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
              {submitError}
            </div>
          )}

          <button
            type="submit"
            disabled={isSubmitting}
            className="inline-flex items-center justify-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
          >
            {isSubmitting ? "Analyzing…" : "Run analysis"}
          </button>
        </form>
      </main>
      <Footer />
    </div>
  );
}