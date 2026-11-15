import type { AnalysisDetailResponse } from "@/lib/types/api";

export { type AnalysisDetailResponse };

interface ReportRecommendation {
  category?: string;
  action?: string;
  priority?: string;
  rationale?: string;
  title?: string;
  description?: string;
  expected_impact?: string;
  action_items?: string[];
  confidence?: number;
}

interface ReportAssessment {
  dimension: string;
  summary: string;
  rationale?: string;
  confidence?: number;
}

interface ReportObservation {
  dimension: string;
  category?: string;
  statement: string;
}

interface ReportEvidence {
  domain?: string;
  category?: string;
  statement: string;
}

const round1 = (value: number): number => Math.round(value * 10) / 10;
const asNumber = (value: unknown): number =>
  typeof value === "number" ? value : 0;
const asString = (value: unknown, fallback = ""): string =>
  typeof value === "string" ? value : fallback;
const asArray = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
const asRecord = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" ? (value as Record<string, unknown>) : {};
const to10 = (value: number): number => round1(value / 10);

function getScores(report: Record<string, unknown>): Record<string, number> {
  const scores: Record<string, number> = {};
  for (const item of asArray(report.scores)) {
    const score = asRecord(item);
    const dimension = asString(score.dimension);
    if (dimension) scores[dimension] = asNumber(score.score);
  }
  return scores;
}

function getAssessments(report: Record<string, unknown>): Record<string, ReportAssessment> {
  const assessments: Record<string, ReportAssessment> = {};
  for (const item of asArray(report.dimension_assessments)) {
    const a = asRecord(item);
    const dimension = asString(a.dimension);
    if (dimension) {
      assessments[dimension] = {
        dimension,
        summary: asString(a.summary),
        rationale: asString(a.rationale),
        confidence: asNumber(a.confidence),
      };
    }
  }
  return assessments;
}

function getObservations(report: Record<string, unknown>): ReportObservation[] {
  return asArray(report.observations).map((item) => {
    const o = asRecord(item);
    return {
      dimension: asString(o.dimension),
      category: asString(o.category),
      statement: asString(o.statement),
    };
  });
}

function getEvidence(report: Record<string, unknown>): ReportEvidence[] {
  return asArray(report.evidence).map((item) => {
    const e = asRecord(item);
    return {
      domain: asString(e.domain),
      category: asString(e.category),
      statement: asString(e.statement),
    };
  });
}

function getRecommendations(report: Record<string, unknown>): ReportRecommendation[] {
  return asArray(report.recommendations).map((item) => {
    const r = asRecord(item);
    return {
      category: asString(r.category),
      action: asString(r.action),
      priority: asString(r.priority),
      rationale: asString(r.rationale),
      title: asString(r.title),
      description: asString(r.description),
      expected_impact: asString(r.expected_impact),
      action_items: asArray(r.action_items).map((a) => asString(a)),
      confidence: asNumber(r.confidence),
    };
  });
}

function extractMarketFigures(text: string): { tam: string; tamGrowth: string } {
  const moneyMatch = text.match(/\$\s*([\d.]+)\s*(trillion|billion|million|\d+[TMB])/i);
  const tam = moneyMatch
    ? `$${moneyMatch[1]}${moneyMatch[2].toLowerCase().startsWith("t") ? "T" : moneyMatch[2].toLowerCase().startsWith("b") ? "B" : "M"}`
    : "Not disclosed";
  const growthMatch = text.match(/([\d.]+)\s*%?\s*(cagr|growth|yoy)/i);
  const tamGrowth = growthMatch ? `${growthMatch[1]}% CAGR` : "Not disclosed";
  return { tam, tamGrowth };
}

const BOILERPLATE = /assessed\s+\w+|no observations available|insufficient data|observation importance|supported by evidence categories|composite \w+ confidence score|domain knowledge covers|founded on observations|derived from observations|based on \d+ observations/i;
const isBoilerplate = (text: string): boolean =>
  BOILERPLATE.test(text) || text.trim().length < 12;

const uniqueLines = (lines: string[], max: number): string[] => {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const line of lines) {
    const key = line.toLowerCase();
    if (line && !seen.has(key) && !isBoilerplate(line)) {
      seen.add(key);
      out.push(line);
    }
    if (out.length >= max) break;
  }
  return out;
};

function riskLevelFor(concern: string): "High" | "Medium" | "Low" {
  if (/below midpoint|low confidence|insufficient data/i.test(concern)) return "High";
  if (/concern|risk|gap/i.test(concern)) return "Medium";
  return "Low";
}

export interface AnalysisResult {
  id: string;
  startupName: string;
  websiteUrl: string;
  description: string;
  analyzedAt: string;
  confidence: number;
  processingTimeMs: number | null;
  engineVersion: string | null;
  founded?: string;
  headquarters?: string;
  productFocus?: string;
  primaryMarket?: string;
  ventureScore: {
    overall: number;
    marketOpportunity: number;
    fundingReadiness: number;
    founderSignal: number;
    competition: number;
    investorMatch: number;
  };
  marketOpportunity: {
    tam: string;
    tamGrowth: string;
    sam: string;
    som: string;
    analysis: string;
    keyTrends: string[];
  };
  fundingReadiness: {
    score: number;
    stage: string;
    strengths: string[];
    considerations: string[];
    recommendedRaise: string;
    timeline: string;
  };
  founderSignal: {
    score: number;
    experience: string;
    trackRecord: string;
    domainExpertise: string;
    networkStrength: string;
    teamCompleteness: string;
  };
  competition: {
    score: number;
    position: string;
    topCompetitors: string[];
    competitiveMoat: string;
    marketShare: string;
  };
  investorMatch: {
    score: number;
    topMatches: string[];
    recommendedApproach: string;
  };
  keyRisks: { name: string; level: "High" | "Medium" | "Low"; description: string; mitigation: string }[];
  keyStrengths: { name: string; description: string; evidence: string }[];
  nextSteps: { priority: number; title: string; description: string; timeline: string; owner: string }[];
}

export function toAnalysisResult(response: AnalysisDetailResponse): AnalysisResult {
  const report = asRecord(response.full_report);
  const features = asRecord(report.features);
  const readiness = asRecord(report.investment_readiness);
  const decision = asRecord(report.investment_decision);
  const decisionRationale = asRecord(decision.rationale);
  const scores = getScores(report);
  const assessments = getAssessments(report);
  const observations = getObservations(report);
  const evidence = getEvidence(report);
  const recommendations = getRecommendations(report);
  const metadata = asRecord(report.analysis_metadata);

  const marketAssessment = assessments.market_opportunity;
  const founderAssessment = assessments.founder_quality;
  const competitionAssessment = assessments.competitive_position;

  const marketEvidence = evidence
    .filter((e) => e.domain === "industry" && e.category === "market_size")
    .map((e) => e.statement);
  const marketText = marketEvidence.join(" ") || marketAssessment?.summary || "";
  const { tam, tamGrowth } = extractMarketFigures(marketText);

  const marketNotes = uniqueLines(
    [
      ...evidence.filter((e) => e.domain === "industry").map((e) => e.statement),
      ...observations.filter((o) => o.dimension === "market_opportunity").map((o) => o.statement),
    ],
    8
  );

  const marketAnalysis =
    marketNotes.length > 0
      ? marketNotes.join(" ")
      : !isBoilerplate(marketAssessment?.summary || "")
      ? marketAssessment?.summary
      : "No detailed market analysis available.";

  const founderObservations = observations
    .filter((o) => o.dimension === "founder_quality")
    .map((o) => o.statement);

  const moatRecommendation = recommendations.find((r) =>
    /moat|defens/i.test(`${r.title} ${r.description}`)
  );

  const strengths = asArray(readiness.key_strengths).map((s) => asString(s));
  const concerns = asArray(readiness.key_concerns).map((s) => asString(s));

  const foundedYear = features.founded_year;
  const capabilities = asArray(features.primary_capabilities)
    .map((c) => asString(c))
    .filter(Boolean);
  const productFocus =
    asString(features.product_category) ||
    asString(features.product_type) ||
    capabilities.join(", ");
  const primaryMarket =
    asString(features.customer_segment) ||
    asString(features.target_market);
  const headquarters =
    asString(features.headquarters_region) ||
    asString(features.geography);

  const marketKeyTrends = marketNotes;

  const risks = concerns.map((concern) => {
    const mitigation = recommendations.find((r) =>
      /risk|moat|traction|competitive/i.test(`${r.title} ${r.description}`)
    );
    return {
      name: concern.split(/[:–—-]/)[0].slice(0, 60) || "Key concern",
      level: riskLevelFor(concern),
      description: concern,
      mitigation: mitigation?.description || "Gather additional data to close this gap.",
    };
  });

  return {
    id: response.id,
    startupName: response.startup_name,
    websiteUrl: response.website,
    description: response.description,
    analyzedAt: response.created_at,
    confidence: response.confidence,
    processingTimeMs: response.processing_time_ms,
    engineVersion: response.engine_version,
    founded:
      typeof foundedYear === "number" || typeof foundedYear === "string"
        ? String(foundedYear)
        : undefined,
    headquarters: headquarters || undefined,
    productFocus: productFocus || undefined,
    primaryMarket: primaryMarket || undefined,
    ventureScore: {
      overall: to10(response.venture_score),
      marketOpportunity: to10(response.market_score),
      fundingReadiness: to10(asNumber(readiness.readiness_score) || response.traction_score),
      founderSignal: to10(response.founder_score),
      competition: to10(scores.competitive_position ?? response.venture_score),
      investorMatch: to10(scores.business_model_viability ?? response.venture_score),
    },
    marketOpportunity: {
      tam,
      tamGrowth,
      sam: "Not disclosed",
      som: "Not disclosed",
      analysis: marketAnalysis || "No market analysis available.",
      keyTrends: marketKeyTrends,
    },
    fundingReadiness: {
      score: to10(asNumber(readiness.readiness_score) || response.venture_score),
      stage: asString(features.funding_stage) || asString(decision.category) || "Not disclosed",
      strengths: strengths.slice(0, 5),
      considerations: concerns.slice(0, 5),
      recommendedRaise: "Not disclosed",
      timeline: "N/A",
    },
    founderSignal: {
      score: to10(response.founder_score),
      experience: founderObservations.find((s) => /team|composition/i.test(s)) || "Not assessed",
      trackRecord: founderObservations.find((s) => /track|experience|previous/i.test(s)) || "Not assessed",
      domainExpertise: founderObservations.find((s) => /domain|expertise/i.test(s)) || "Not assessed",
      networkStrength: founderObservations.find((s) => /network|relation/i.test(s)) || "Not assessed",
      teamCompleteness:
        founderObservations.find((s) => /team|profile|founder/i.test(s)) ||
        founderAssessment?.summary ||
        "Not assessed",
    },
    competition: {
      score: to10(scores.competitive_position ?? 50),
      position: competitionAssessment?.summary || "Not assessed",
      topCompetitors: [],
      competitiveMoat: moatRecommendation?.description || "Not assessed",
      marketShare: "Not disclosed",
    },
    investorMatch: {
      score: to10(scores.business_model_viability ?? response.venture_score),
      topMatches: [],
      recommendedApproach:
        asString(decisionRationale.key_evidence_summary) ||
        asString(decisionRationale.why_not_higher) ||
        asString(readiness.summary) ||
        "Engage with the founding team to close the identified data gaps.",
    },
    keyRisks: risks,
    keyStrengths: strengths.map((s) => ({
      name: s.split(/[:–—-]/)[0].slice(0, 48) || "Strength",
      description: s,
      evidence: asString(metadata.engine_version) || "Predictron engine",
    })),
    nextSteps: recommendations.map((r, idx) => ({
      priority: idx + 1,
      title: r.title || r.action || `Recommendation ${idx + 1}`,
      description:
        r.description || r.action || r.rationale || "Follow up with the founding team.",
      timeline: r.priority === "high" ? "Immediate" : r.priority === "low" ? "Later" : "Short-term",
      owner: "Investor",
    })),
  };
}